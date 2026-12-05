"""A packed raw-text bake through gigatoken in one call over the whole text column, for a run of one process.

``datasets``' map encodes a gigatoken text bake in worker processes that each start with an empty pretoken cache, so
each redoes the merges of the same frequent words, and it hands every batch to Python as strings and back. Here the
column's own Arrow buffers go to one ``encode_batch`` on gigatoken's thread pool, whose workers share their caches,
and the rows come back as Arrow arrays assembled on threads. The rows are the ones the map would write, in the same
order and with the same features.
"""

from __future__ import annotations

import logging
import os

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Features, List, Value
from datasets.info import DatasetInfo
from datasets.table import InMemoryTable

from halo.hardware import available_cpu_count
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

INPUT_IDS_FEATURES = Features({"input_ids": List(Value("int64"))})


def native_text_bake(
    dataset: Dataset, text_field: str, encoder: object, eos_id: int, fingerprint: str
) -> Dataset | None:
    """``dataset``'s non-empty ``text_field`` documents → one ``input_ids`` row each, ids then ``eos_id``, as the
    batched text map writes them; ``None`` where this path does not apply (a multi-rank run, whose ranks share the
    map's cache file, a dataset viewed through an index mapping, or a non-string column), which keeps the map."""
    if is_multi_rank_run() or dataset._indices is not None or text_field not in dataset.column_names:
        return None
    column = dataset.data.table.column(text_field)
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return None
    strings = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
    kept = pc.and_(pc.is_valid(strings), pc.greater(pc.binary_length(strings), 0))
    if not pc.all(kept).as_py():
        strings = strings.filter(kept)
    threads = max(1, min(available_cpu_count(), os.cpu_count() or 1))
    rows = encoder.encode_strings_with_eos(strings, eos_id, threads)
    table = InMemoryTable(pa.table({"input_ids": rows}, schema=INPUT_IDS_FEATURES.arrow_schema))
    return Dataset(table, info=DatasetInfo(features=INPUT_IDS_FEATURES), fingerprint=fingerprint)
