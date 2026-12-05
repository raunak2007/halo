"""A packed raw-text bake through gigatoken in forked workers of its own, for a run of one process.

``datasets``' map starts a pool, ships each worker its shard, writes one cache file per worker and reads them back;
for a bake whose encoder spends a fraction of a second per worker, that machinery is most of the stage. Here each
forked worker reads its contiguous slice of the text column from the parent's memory, encodes it with the inherited
encoder and writes its rows as one Arrow file in the datasets cache; the parent memory-maps the files in order. The
rows are the ones the map would write, in the same order.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Features, List, Value, concatenate_datasets

from halo.data.pipeline.coordinated_map import datasets_cache_dir
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

INPUT_IDS_FEATURES = Features({"input_ids": List(Value("int64"))})


def native_text_bake(
    dataset: Dataset, text_field: str, encode_with_eos: Callable, eos_id: int, num_proc: int, cache_name: str
) -> Dataset | None:
    """``dataset``'s non-empty ``text_field`` documents → one ``input_ids`` row each, ids then ``eos_id``, as the
    batched text map writes them; ``None`` where this path does not apply (a multi-rank run, a dataset viewed
    through an index mapping, a non-string column, or no ``fork``), which keeps the map."""
    if is_multi_rank_run() or not hasattr(os, "fork") or dataset._indices is not None:
        return None
    if text_field not in dataset.column_names:
        return None
    column = dataset.data.table.column(text_field)
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return None
    cache_dir = datasets_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.join(cache_dir, cache_name.removesuffix(".arrow"))
    bounds = _balanced_bounds(column, max(1, num_proc))
    paths = [f"{stem}_native_{index:05d}_of_{len(bounds) - 1:05d}.arrow" for index in range(len(bounds) - 1)]
    if not all(os.path.exists(path) for path in paths):
        _encode_in_workers(column, bounds, paths, encode_with_eos, eos_id)
    shards = [Dataset.from_file(path) for path in paths]
    return shards[0] if len(shards) == 1 else concatenate_datasets(shards)


def _balanced_bounds(column: pa.ChunkedArray, parts: int) -> list[int]:
    """Row bounds of ``parts`` contiguous slices holding about equal text bytes, since encode time follows bytes."""
    rows = len(column)
    parts = min(parts, max(1, rows))
    lengths = pc.fill_null(pc.binary_length(column), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    cumulative = np.cumsum(lengths)
    total = int(cumulative[-1]) if rows else 0
    if total == 0:
        return [round(rows * index / parts) for index in range(parts + 1)]
    cuts = np.searchsorted(cumulative, [total * index / parts for index in range(1, parts)], side="left")
    return sorted({0, rows, *(int(cut) + 1 for cut in cuts)})


def _encode_in_workers(
    column: pa.ChunkedArray, bounds: list[int], paths: list[str], encode_with_eos: Callable, eos_id: int
) -> None:
    """Fork one worker per slice; each writes its rows to its path whole, renamed into place, or exits non-zero."""
    token = uuid.uuid4().hex
    children = {}
    for index, path in enumerate(paths):
        pid = os.fork()
        if pid == 0:  # the worker: never returns into the parent's stack
            status = 1
            try:
                _write_slice(
                    column, bounds[index], bounds[index + 1], path, f"{path}.{token}.partial", encode_with_eos, eos_id
                )
                status = 0
            except BaseException:
                logger.exception("Native text bake worker %d failed", index)
            finally:
                os._exit(status)
        children[pid] = index
    failed = []
    for pid, index in children.items():
        _, status = os.waitpid(pid, 0)
        if os.waitstatus_to_exitcode(status) != 0:
            failed.append(index)
    for path in paths:
        partial = f"{path}.{token}.partial"
        if os.path.exists(partial):
            os.remove(partial)
    if failed:
        raise RuntimeError(f"native text bake workers {failed} failed; see their logged tracebacks")


def _write_slice(
    column: pa.ChunkedArray, start: int, stop: int, path: str, partial: str, encode_with_eos: Callable, eos_id: int
) -> None:
    texts = column.slice(start, stop - start).combine_chunks()
    texts = texts.filter(pc.and_(pc.is_valid(texts), pc.greater(pc.binary_length(texts), 0))).to_pylist()
    table = pa.table({"input_ids": encode_with_eos(texts, eos_id)}, schema=INPUT_IDS_FEATURES.arrow_schema)
    with pa.OSFile(partial, "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=1000)
    os.replace(partial, path)
