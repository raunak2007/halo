"""A raw-text bake's encode, started on a thread as soon as its column is decoded, before the column's Arrow cache
file is written and read back, or in place of that file where the load keeps the decoded table in memory. The bake
takes it only for the encoder it was made with and the same column (of that file, or the same Arrow buffers);
otherwise it encodes the column itself."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Sequence
from typing import Any

import pyarrow as pa

from halo.model_loading.gigatoken_process import column_digest

logger = logging.getLogger(__name__)


class EarlyTextEncode:
    """One text column's encode by ``encode``, made for the gigatoken encoder ``native()`` gives and ``eos_id``."""

    def __init__(
        self,
        text_field: str,
        native: Callable[[], Any],
        eos_id: int,
        encode: Callable[[pa.ChunkedArray], pa.ChunkedArray | None],
    ) -> None:
        self.text_field, self.native, self.eos_id = text_field, native, eos_id
        self._encode = encode
        self._thread: threading.Thread | None = None
        self._source: str | None = None
        self._digest: str | None = None
        # Held for a column kept in memory, so its buffers cannot be freed and their addresses reused before the take.
        self._column: pa.ChunkedArray | None = None
        self._rows: pa.ChunkedArray | None = None
        self._held: tuple[object, ...] = ()
        self._releaser: threading.Thread | None = None
        # Pieces of the column fed as they decode, and the queue the encode thread takes them from.
        self._pieces: list[pa.Array] = []
        self._queue: queue.SimpleQueue[pa.Array | None] | None = None

    def feed(self, piece: pa.Array) -> None:
        """Encode ``piece``, the next piece of the column in order, on the encode thread while later pieces decode.
        :meth:`start` then ends the feed: its column must be exactly the pieces fed, or the take gives ``None``."""
        if self._queue is None:
            if self._thread is not None:
                return
            self._queue = queue.SimpleQueue()
            self._thread = threading.Thread(
                target=self._run_pieces, args=(self._queue,), name="halo-early-text-encode", daemon=True
            )
            self._thread.start()
        self._pieces.append(piece)
        self._queue.put(piece)

    def _run_pieces(self, pieces: queue.SimpleQueue[pa.Array | None]) -> None:
        rows: list[pa.Array] = []
        failed = False
        while (piece := pieces.get()) is not None:
            if failed:
                continue
            try:
                encoded = self._encode(pa.chunked_array([piece]))
            except Exception as error:  # noqa: BLE001 (the bake encodes the column itself)
                logger.debug(f"early encode of a piece of {self.text_field!r} failed ({error!r})")
                encoded = None
            if encoded is None:
                failed = True
            else:
                rows.extend(encoded.chunks)
        if not failed and rows:
            self._rows = pa.chunked_array(rows)

    def start(self, source: str | None, column: pa.ChunkedArray, hold: Sequence[object] = ()) -> None:
        """Encode ``column`` on a thread: it is about to be written as column ``text_field`` of the Arrow file
        ``source``, or, where ``source`` is None, kept in memory as that column of the loaded table. ``hold`` is kept
        alive until the take or :meth:`release`: a file mapping the column was decoded from, whose unmapping would
        otherwise delay the encode's start."""
        if self._queue is not None:
            self._end_feed(source, column, hold)
            return
        if self._thread is not None:
            return
        self._source, self._digest = source, column_digest(column)
        self._column = column if source is None else None
        self._held = tuple(hold)
        self._thread = threading.Thread(target=self._run, args=(column,), name="halo-early-text-encode", daemon=True)
        self._thread.start()

    def _end_feed(self, source: str | None, column: pa.ChunkedArray, hold: Sequence[object]) -> None:
        """End the feed: the rows stand for ``column`` only if it is a table kept in memory over exactly the pieces
        fed, in order."""
        queued, self._queue = self._queue, None
        queued.put(None)
        fed = pa.chunked_array(self._pieces, type=column.type) if self._pieces else None
        self._pieces = []
        if source is not None or not _same_buffers(column, fed):
            return  # no digest matches None: the take gives None
        self._source, self._digest, self._column = None, column_digest(column), column
        self._held = tuple(hold)

    def _run(self, column: pa.ChunkedArray) -> None:
        try:
            self._rows = self._encode(column)
        except Exception as error:  # noqa: BLE001 (the bake encodes the column itself)
            logger.debug(f"early encode of {self.text_field!r} failed ({error!r})")

    def take(self, source: str | None, column: pa.ChunkedArray, native: Any, eos_id: int) -> pa.ChunkedArray | None:
        """The rows of ``column``, column ``text_field`` of the Arrow file ``source`` (None for a table in memory), if
        this encode was made with ``native`` and ``eos_id`` and started on that column of that file, or on these very
        buffers; ``None`` otherwise. What ``start`` was given to hold is released either way, on a thread of its own,
        so unmapping a file does not delay the bake."""
        try:
            if self._thread is None or eos_id != self.eos_id or native is not self.native():
                return None
            self._thread.join()
            if source != self._source or column_digest(column) != self._digest:
                return None
            if self._source is None and not _same_buffers(column, self._column):
                return None
            return self._rows
        finally:
            self._release_on_thread()

    def release(self) -> None:
        """Drop what ``start`` was given to hold."""
        self._held = ()

    def _release_on_thread(self) -> None:
        held, self._held = self._held, ()
        if held:
            self._releaser = threading.Thread(target=held.__len__, name="halo-early-text-release", daemon=True)
            del held  # the thread's target keeps the tuple alive until the thread ends
            self._releaser.start()


def _same_buffers(column: pa.ChunkedArray, started: pa.ChunkedArray | None) -> bool:
    """Whether ``column`` is a view of exactly the memory ``started`` holds: the same chunks over the same buffers."""
    if started is None or column.num_chunks != started.num_chunks:
        return False
    for chunk, other in zip(column.chunks, started.chunks, strict=True):
        if chunk.offset != other.offset or len(chunk) != len(other):
            return False
        mine, theirs = chunk.buffers(), other.buffers()
        if len(mine) != len(theirs):
            return False
        for a, b in zip(mine, theirs, strict=True):
            if (a is None) != (b is None) or (a is not None and (a.address, a.size) != (b.address, b.size)):
                return False
    return True


def wants_early_text_encode(schema: pa.Schema) -> bool:
    """Whether an encode is offered for a string column of a table with ``schema``."""
    return any(field in schema.names and pa.types.is_string(schema.field(field).type) for field in offered_encodes)


# By text field: each encode offered and not yet taken by a bake.
offered_encodes: dict[str, EarlyTextEncode] = {}


def offer_early_text_encode(encode: EarlyTextEncode) -> None:
    """Let the next single-row-group load of a column named ``encode.text_field`` start ``encode`` on it."""
    offered_encodes[encode.text_field] = encode


def early_text_piece_sinks(schema: pa.Schema) -> dict[str, Callable[[pa.Array], None]]:
    """By string column of ``schema``: where to feed its pieces as they decode, for each offered encode."""
    return {
        field: encode.feed
        for field, encode in offered_encodes.items()
        if field in schema.names and pa.types.is_string(schema.field(field).type)
    }


def start_early_text_encodes(source: str | None, table: pa.Table, hold: Sequence[object] = ()) -> None:
    """Start each offered encode whose column ``table``, the whole content of the Arrow file ``source`` (None for a
    table the load keeps in memory), holds; each started encode holds ``hold`` until its take."""
    for field, encode in offered_encodes.items():
        if field in table.column_names and pa.types.is_string(table.schema.field(field).type):
            encode.start(source, table.column(field), hold)


def take_early_text_encode(field: str) -> EarlyTextEncode | None:
    """The encode offered for column ``field``, no longer offered; ``None`` if there is none."""
    return offered_encodes.pop(field, None)


def withdraw_early_text_encode(field: str) -> None:
    """Stop offering the encode for column ``field``, if any, and release what it holds."""
    if (encode := offered_encodes.pop(field, None)) is not None:
        encode.release()


def release_early_text_encode_holds() -> None:
    """Release what every encode still offered holds: a bake that did not take its encode keeps no file mapped."""
    for encode in offered_encodes.values():
        encode.release()
