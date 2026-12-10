"""A packed raw-text bake through gigatoken in one call over the whole text column, for a run of one process.

The column's Arrow buffers go to one ``encode_batch`` on gigatoken's thread pool, whose threads share their pretoken
caches where forked map workers each start cold, and the rows come back as Arrow arrays: the rows and order the map
would write, stored as int32 where the encoder writes int32 (the token ids are unchanged)."""

from __future__ import annotations

import logging
import os

import pyarrow as pa
from datasets import Dataset, Features, List, Value
from datasets.info import DatasetInfo
from datasets.table import InMemoryTable

from halo.hardware import available_cpu_count
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)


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
    threads = max(1, min(available_cpu_count(), os.cpu_count() or 1))
    files = dataset.cache_files
    source_file = files[0]["filename"] if len(files) == 1 else None
    rows = encoder.encode_column_with_eos(column, source_file, text_field, eos_id, threads)
    features = Features({"input_ids": List(Value(str(rows.type.value_type)))})
    table = InMemoryTable(pa.table({"input_ids": rows}, schema=features.arrow_schema))
    return Dataset(table, info=DatasetInfo(features=features), fingerprint=fingerprint)
