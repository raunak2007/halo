"""A spawned process that builds gigatoken's encoder while the parent loads the HF tokenizer, then encodes a text bake.

Both builds hold the GIL, so they overlap only across processes; a spawned one shares no pages a parent's writes would
copy, as a forked one does. It runs this file as a script, without Halo. The bake checks it on the equivalence probes,
and text and ids cross by memory-mapped files; any mismatch or failure leaves the encode to the parent."""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import logging
import multiprocessing.connection
import os
import socket
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

try:
    import awkward
    import gigatoken
except ImportError:  # gigatoken is an optional extra; without it the bake keeps the HF encoder
    awkward = gigatoken = None

logger = logging.getLogger(__name__)

# glibc's heap settings for the process, unless the environment sets them: by default the heap is trimmed back to the
# OS as gigatoken's threads free their growing output and faulted in again as they regrow it, a third of the encode on
# 16 CPUs. Other C libraries ignore them.
_PROCESS_MALLOC_ENV = {"MALLOC_TOP_PAD_": str(256 << 20), "MALLOC_TRIM_THRESHOLD_": str(1 << 30)}

# How far the process lowers its scheduling priority below the parent's.
_PROCESS_NICENESS = 10

# The most bytes of text one Arrow string array reaches with its int32 offsets.
STRING_ARRAY_TEXT_LIMIT = np.iinfo(np.int32).max

# Processes started for a tokenizer source and not yet taken by a bake, by source.
started_processes: dict[str, GigatokenProcess] = {}


def _text_bytes(column: pa.ChunkedArray) -> int:
    """The bytes of text ``column``'s string chunks address, read from their int32 offsets."""
    total = 0
    for chunk in column.chunks:
        if len(chunk):
            offsets = np.frombuffer(chunk.buffers()[1], dtype=np.int32)
            total += int(offsets[chunk.offset + len(chunk)]) - int(offsets[chunk.offset])
    return total


def kept_strings(column: pa.ChunkedArray) -> pa.Array:
    """``column``'s non-null, non-empty strings as one array, in order: the documents a packed text bake encodes. A
    multi-chunk string column holding more text than one string array addresses comes back as a large string array."""
    if column.num_chunks > 1 and pa.types.is_string(column.type) and _text_bytes(column) > STRING_ARRAY_TEXT_LIMIT:
        column = column.cast(pa.large_string())
    strings = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
    if strings.null_count == 0:
        # Read from the offsets alone, without pyarrow's compute kernels, which a fresh interpreter loads on first use.
        width = np.int64 if pa.types.is_large_string(strings.type) else np.int32
        offsets = np.frombuffer(strings.buffers()[1], dtype=width)[strings.offset : strings.offset + len(strings) + 1]
        if bool((offsets[1:] > offsets[:-1]).all()):
            return strings
    kept = pc.and_kleene(pc.is_valid(strings), pc.greater(pc.binary_length(strings), 0))  # a null row is not kept
    return strings if pc.all(kept).as_py() else strings.filter(kept)


def column_digest(column: pa.ChunkedArray) -> str:
    """A digest of ``column``'s row count, chunking and string offsets: two string columns with the same digest, read
    from the same file, hold the same strings."""
    digest = hashlib.blake2b(digest_size=16)
    for chunk in column.chunks:
        width = 8 if pa.types.is_large_string(chunk.type) else 4
        offsets = chunk.buffers()[1]
        digest.update(f"{len(chunk)}|{chunk.offset}|".encode())
        if offsets is not None:
            digest.update(memoryview(offsets)[chunk.offset * width : (chunk.offset + len(chunk) + 1) * width])
    return digest.hexdigest()


def _shared_dir() -> str:
    return "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()


class GigatokenProcess:
    """The parent's handle on a spawned gigatoken process."""

    def __init__(
        self, child: subprocess.Popen, conn: multiprocessing.connection.Connection, source: str, text_field: str
    ) -> None:
        self.child, self._conn, self.source, self.text_field = child, conn, source, text_field
        self._closed = False
        self._prefetching = False
        self._sent_probes: list[str] | None = None

    @classmethod
    def start(cls, source: str, text_field: str = "text") -> GigatokenProcess | None:
        """Spawn a process building gigatoken's encoder from ``source`` (a tokenizer directory or Hub id), for a bake
        of column ``text_field``, or ``None`` where gigatoken is not installed."""
        if gigatoken is None:
            return None
        ours, theirs = socket.socketpair()
        with theirs:
            child = subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__), str(theirs.fileno()), source],
                pass_fds=(theirs.fileno(),),
                stdin=subprocess.DEVNULL,
                env={**_PROCESS_MALLOC_ENV, **os.environ},
            )
        process = cls(child, multiprocessing.connection.Connection(ours.detach()), source, text_field)
        atexit.register(process.reap)
        return process

    def _call(self, *request: Any, sent: bool = False) -> Any:
        """Send ``request`` (unless ``sent``: already on its way) and return the process's answer; ``None`` if the
        process failed or is gone."""
        if self._closed:
            return None
        if not sent and self._sent_probes is not None:
            self.encode(self._sent_probes)  # answers come in order: collect the early probes' first
        try:
            if not sent:
                self._conn.send(request)
            status, payload = self._conn.recv()
        except (EOFError, OSError) as exc:
            logger.info("gigatoken process %d is gone (%s).", self.child.pid, exc)
            self.close()
            return None
        if status != "ok":
            logger.info("gigatoken process %d: %s", self.child.pid, payload)
            return None
        return payload

    def prefetch(self, path: str) -> None:
        """Let the process start encoding column ``text_field`` of the Arrow file at ``path`` before the bake asks for
        it; the bake's request still checks the column's digest. Only the first file offered is prefetched."""
        if self._closed or self._prefetching:
            return
        self._prefetching = True
        try:
            self._conn.send(("prefetch", path, self.text_field))
        except (EOFError, OSError):
            self.close()

    def send_probes(self, texts: list[str]) -> None:
        """Ask for ``texts``'s ids now, so the process answers them as soon as it is built, before any prefetched
        encode runs beside them; ``encode`` of the same texts then collects the answer."""
        if self._closed or self._sent_probes is not None or self._prefetching:
            return
        try:
            self._conn.send(("encode", texts))
        except (EOFError, OSError):
            self.close()
            return
        self._sent_probes = texts

    def encode(self, texts: list[str]) -> list[list[int]] | None:
        """Each of ``texts``'s ids through the process's encoder, one ``encode`` per text, as the probes run it."""
        if self._sent_probes is not None:
            sent, self._sent_probes = self._sent_probes, None
            answer = self._call("encode", sent, sent=True)
            if sent == texts or answer is None:
                return answer
        return self._call("encode", texts)

    def encode_file_column_with_eos(
        self, path: str, field: str, digest: str, eos_id: int, threads: int
    ) -> pa.ChunkedArray | None:
        """The packed text bake's rows for column ``field`` of the Arrow file at ``path`` (one ``list<int64>`` row
        per non-empty document: its ids, then ``eos_id``), as one chunk per thread; ``None`` if the file's column
        does not have ``digest`` or the process failed."""
        answer = self._call("encode_file", path, field, digest, eos_id, threads)
        if answer is None:
            return None
        shared, bounds_list, rows = answer
        try:
            with pa.memory_map(shared) as mapped:
                buffer = mapped.read_buffer()
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(shared)  # the mapping outlives the name
        offsets = np.frombuffer(buffer, dtype=np.int64, count=rows + 1)
        values_at = (rows + 1) * 8
        chunks = []
        for start, stop in zip(bounds_list[:-1], bounds_list[1:], strict=True):
            local = offsets[start : stop + 1]
            first, last = int(local[0]), int(local[-1])
            values = pa.Array.from_buffers(
                pa.int64(), last - first, [None, buffer.slice(values_at + first * 8, (last - first) * 8)]
            )
            chunks.append(pa.ListArray.from_arrays(pa.array((local - first).astype(np.int32)), values))
        return pa.chunked_array(chunks, type=pa.list_(pa.int64()))

    def close(self) -> None:
        """Tell the process to exit, without waiting while it frees what it encoded; ``reap`` collects it."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._conn.send(("close",))
        with contextlib.suppress(Exception):
            self._conn.close()

    def reap(self) -> None:
        """Close the process and wait for it to exit, killing it after 10 s."""
        self.close()
        try:
            self.child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()


def start_gigatoken_process(source: str, text_field: str = "text") -> None:
    """Spawn a gigatoken process for ``source`` and a bake of column ``text_field``, unless one is already waiting."""
    if source not in started_processes and (process := GigatokenProcess.start(source, text_field)) is not None:
        started_processes[source] = process


def prefetch_text_bake(path: str) -> None:
    """Offer the Arrow file at ``path``, just loaded, to every process still waiting for its bake."""
    for process in started_processes.values():
        process.prefetch(path)


def find_gigatoken_process(source: str) -> GigatokenProcess | None:
    """The process started for ``source`` and still waiting for its bake, left in place; ``None`` if there is none."""
    return started_processes.get(source)


def take_gigatoken_process(source: str) -> GigatokenProcess | None:
    """The process started for ``source``, now the caller's to use and close; ``None`` if none was started."""
    return started_processes.pop(source, None)


def _warm(native: Any) -> None:
    """Start what the first bake would otherwise start on its clock, while the parent is still loading: awkward's
    layouts and gigatoken's Rayon pool."""
    native.encode_batch(awkward.Array(["warm up the pool"] * 64), parallel=True)


def _serve(conn: multiprocessing.connection.Connection, source: str) -> None:
    native = None
    failure = None
    prefetched: dict[str, Any] = {}
    try:
        native = gigatoken.Tokenizer(source)
        _warm(native)
    except Exception as exc:  # noqa: BLE001 (reported on the first request)
        failure = f"gigatoken cannot load {source} ({exc!r})"
    while True:
        try:
            request = conn.recv()
        except (EOFError, OSError):
            return
        kind = request[0]
        if kind == "close":
            return
        if kind == "prefetch":
            if failure is None and not prefetched:
                prefetched["key"] = request[1:]
                prefetched["future"] = ThreadPoolExecutor(max_workers=1).submit(_encoded, native, *request[1:])
            continue
        if failure is not None:
            conn.send(("error", failure))
            continue
        try:
            if kind == "encode":
                conn.send(("ok", [native.encode(text).tolist() for text in request[1]]))
            elif kind == "encode_file":
                path, field, digest, eos_id, threads = request[1:]
                encoded = None
                if prefetched.get("key") == (path, field):
                    with contextlib.suppress(Exception):  # a failed prefetch is redone below and reports its error
                        encoded = prefetched["future"].result()
                    if encoded is not None and encoded[0] != digest:
                        encoded = None
                if encoded is None:
                    encoded = _encoded(native, path, field, digest)
                conn.send(("ok", _write_rows(*encoded[1:], eos_id, threads)))
            else:
                conn.send(("error", f"unknown request {kind!r}"))
        except Exception as exc:  # noqa: BLE001
            conn.send(("error", repr(exc)))


def _encoded(native: Any, path: str, field: str, digest: str | None = None) -> tuple[str, int, Any, Any]:
    """Column ``field`` of the Arrow file at ``path`` encoded: its digest, its kept row count, and the ids' offsets
    and values. Raises if the column is missing or, where ``digest`` is given, has another digest."""
    with pa.memory_map(path) as source:
        table = pa.ipc.open_stream(source).read_all()
    if field not in table.column_names:
        raise ValueError(f"{path} has no column {field!r}")
    column = table.column(field)
    found = column_digest(column)
    if digest is not None and found != digest:
        raise ValueError(f"the column {field!r} of {path} is not the bake's")
    strings = kept_strings(column)
    width = np.int64 if pa.types.is_large_string(strings.type) else np.int32
    text_offsets = np.frombuffer(strings.buffers()[1], dtype=width)[strings.offset : strings.offset + len(strings) + 1]
    text = awkward.contents.ListOffsetArray(
        awkward.index.Index64(text_offsets.astype(np.int64)),
        awkward.contents.NumpyArray(
            np.frombuffer(strings.buffers()[2], dtype=np.uint8), parameters={"__array__": "char"}
        ),
        parameters={"__array__": "string"},
    )
    layout = awkward.to_layout(native.encode_batch(awkward.Array(text), parallel=True))
    return found, len(strings), np.asarray(layout.offsets.data, dtype=np.int64), np.asarray(layout.content.data)


def _write_rows(rows: int, ids_offsets: Any, ids: Any, eos_id: int, threads: int) -> tuple[str, list[int], int]:
    """Each row's ids then ``eos_id``, written as int64 offsets and values into a shared-memory file on ``threads``
    threads: the file's path, the row bounds of each thread's part, and the row count."""
    # Row i shifts right by i, one EOS slot per earlier row; each row's last slot takes its EOS.
    offsets = ids_offsets - ids_offsets[0] + np.arange(rows + 1, dtype=np.int64)
    shared = os.path.join(_shared_dir(), f"halo-gigatoken-{os.getpid()}-{uuid.uuid4().hex}.bin")
    size = (rows + 1) * 8 + int(offsets[-1]) * 8
    with open(shared, "w+b") as handle:
        handle.truncate(max(size, 1))
    out = np.memmap(shared, dtype=np.uint8, mode="r+", shape=(max(size, 1),))
    out_offsets = np.ndarray((rows + 1,), dtype=np.int64, buffer=out, offset=0)
    out_values = np.ndarray((int(offsets[-1]),), dtype=np.int64, buffer=out, offset=(rows + 1) * 8)
    out_offsets[:] = offsets
    bounds = np.linspace(0, rows, max(1, min(threads, rows)) + 1).astype(np.int64)

    def fill(start: int, stop: int) -> None:
        first, last = int(offsets[start]), int(offsets[stop])
        values = out_values[first:last]
        ends = offsets[start + 1 : stop + 1] - first - 1
        keep = np.ones(last - first, dtype=bool)
        keep[ends] = False
        values[keep] = ids[ids_offsets[start] : ids_offsets[stop]]
        values[ends] = eos_id

    with ThreadPoolExecutor(max_workers=len(bounds) - 1) as pool:
        list(pool.map(fill, bounds[:-1], bounds[1:]))
    out.flush()
    return shared, [int(bound) for bound in bounds], rows


if __name__ == "__main__":
    # Below the parent's priority: a prefetched encode on every CPU must not slow the parent's own steps to the bake.
    with contextlib.suppress(OSError):
        os.nice(_PROCESS_NICENESS)
    _serve(multiprocessing.connection.Connection(int(sys.argv[1])), sys.argv[2])
    os._exit(0)  # the parent has what it needs; skip freeing the encoded rows at interpreter exit
