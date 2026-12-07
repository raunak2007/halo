"""A raw-text bake's encode, started on a thread as soon as its column is decoded and before the column's Arrow cache
file is written and read back. The bake takes it only for the encoder it was made with and the same column of that
file; otherwise it encodes the column itself."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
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
        self._rows: pa.ChunkedArray | None = None

    def start(self, source: str, column: pa.ChunkedArray) -> None:
        """Encode ``column`` on a thread: it is about to be written as column ``text_field`` of the Arrow file
        ``source``."""
        if self._thread is not None:
            return
        self._source, self._digest = source, column_digest(column)
        self._thread = threading.Thread(target=self._run, args=(column,), name="halo-early-text-encode", daemon=True)
        self._thread.start()

    def _run(self, column: pa.ChunkedArray) -> None:
        try:
            self._rows = self._encode(column)
        except Exception as error:  # noqa: BLE001 (the bake encodes the column itself)
            logger.debug(f"early encode of {self.text_field!r} failed ({error!r})")

    def take(self, source: str, column: pa.ChunkedArray, native: Any, eos_id: int) -> pa.ChunkedArray | None:
        """The rows of ``column``, column ``text_field`` of ``source``, if this encode was made with ``native`` and
        ``eos_id`` and started on that column of that file; ``None`` otherwise."""
        if self._thread is None or eos_id != self.eos_id or native is not self.native():
            return None
        self._thread.join()
        if source != self._source or column_digest(column) != self._digest:
            return None
        return self._rows


# By text field: each encode offered and not yet taken by a bake.
offered_encodes: dict[str, EarlyTextEncode] = {}


def offer_early_text_encode(encode: EarlyTextEncode) -> None:
    """Let the next single-row-group load of a column named ``encode.text_field`` start ``encode`` on it."""
    offered_encodes[encode.text_field] = encode


def start_early_text_encodes(source: str, table: pa.Table) -> None:
    """Start each offered encode whose column ``table``, the whole content of the Arrow file ``source``, holds."""
    for field, encode in offered_encodes.items():
        if field in table.column_names and pa.types.is_string(table.schema.field(field).type):
            encode.start(source, table.column(field))


def take_early_text_encode(field: str) -> EarlyTextEncode | None:
    """The encode offered for column ``field``, no longer offered; ``None`` if there is none."""
    return offered_encodes.pop(field, None)
