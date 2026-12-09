"""A local path classified as a data file loads, the form the rejection-sampling scripts emit; a
``load_from_disk``-only route reads just ``save_to_disk`` directories."""

import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import ClassLabel, Dataset, Features, Value, load_dataset

from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.paths import parse_dataset_source

ROWS = [{"prompt": "a", "label": 0}, {"prompt": "b", "label": 1}, {"prompt": "c", "label": 2}]


def test_jsonl_file_loads_the_rows_it_contains(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS))

    assert parse_dataset_source(str(path))[0] == "local"
    loaded = load_dataset_from_source(str(path))

    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS), f"expected {len(ROWS)} rows, got {len(train)}"
    assert train["prompt"] == ["a", "b", "c"]


@pytest.mark.parametrize("suffix", [".json", ".parquet", ".csv"])
def test_every_advertised_file_extension_loads(tmp_path, suffix):
    """Each extension `parse_dataset_source` accepts needs a builder, or the claim is false."""
    path = tmp_path / f"samples{suffix}"
    dataset = Dataset.from_list(ROWS)
    if suffix == ".json":
        path.write_text(json.dumps(ROWS))
    elif suffix == ".parquet":
        dataset.to_parquet(str(path))
    else:
        dataset.to_csv(str(path))

    loaded = load_dataset_from_source(str(path))
    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS)


def _parquet_files(tmp_path):
    """Parquet files of the shapes the fast reader must match ``load_dataset`` on."""
    rows = [
        {
            "text": f"row {index}" if index % 7 else None,
            "ids": list(range(index % 5)),
            "meta": {"n": index, "tag": "x"},
        }
        for index in range(50)
    ]
    plain = tmp_path / "plain.parquet"
    pq.write_table(pa.Table.from_pylist(rows), plain, row_group_size=8)
    featured = tmp_path / "featured.parquet"
    features = Features({"prompt": Value("string"), "label": ClassLabel(names=["a", "b", "c"])})
    Dataset.from_list(ROWS, features=features).to_parquet(str(featured))
    return [plain, featured]


@pytest.mark.parametrize("index", [0, 1])
def test_a_local_parquet_file_loads_as_load_dataset_gives_it(tmp_path, monkeypatch, index):
    """Same features, schema and rows as datasets' parquet builder, across row groups, nulls, nested and list columns,
    and a file carrying datasets' own features."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = str(_parquet_files(tmp_path)[index])
    ours = load_dataset_from_source(path)["train"]
    theirs = load_dataset("parquet", data_files=path, cache_dir=str(tmp_path / "builder"))["train"]
    assert ours.features == theirs.features
    assert ours.data.table.equals(theirs.data.table)
    assert ours.cache_files and ours.cache_files[0]["filename"].startswith(str(tmp_path / "cache"))


def test_a_local_parquet_row_group_reads_back_as_one_chunk(tmp_path, monkeypatch):
    """A whole-column consumer, such as the native text bake, then reads a row group's text without a copy."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "groups.parquet"
    pq.write_table(pa.table({"text": [f"row {index}" for index in range(5000)]}), path, row_group_size=2000)
    column = load_dataset_from_source(str(path))["train"].data.table.column("text")
    assert [len(chunk) for chunk in column.chunks] == [2000, 2000, 1000]


def test_a_local_parquet_file_is_read_once_until_it_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "rows.parquet"
    Dataset.from_list(ROWS).to_parquet(str(path))
    # Counts row-group decodes: every load opens the file's footer, to see whether a bake's encode can start on it.
    reads = []
    original = loading._read_row_group
    monkeypatch.setattr(loading, "_read_row_group", lambda *a, **k: reads.append(a[0]) or original(*a, **k))
    assert load_dataset_from_source(str(path))["train"]["label"] == [0, 1, 2]
    assert load_dataset_from_source(str(path))["train"]["label"] == [0, 1, 2]
    assert len(reads) == 1
    Dataset.from_list(ROWS[:2]).to_parquet(str(path))
    os.utime(path, ns=(1, 1))
    assert load_dataset_from_source(str(path))["train"]["label"] == [0, 1]
    assert len(reads) == 2
    assert not [name for name in os.listdir(tmp_path / "cache") if name.endswith(".partial")]


def test_saved_directory_still_loads_through_load_from_disk(tmp_path):
    """The file branch must not capture the directory form it shares a source type with."""
    directory = tmp_path / "saved"
    Dataset.from_list(ROWS).save_to_disk(str(directory))

    loaded = load_dataset_from_source(str(directory))
    assert len(loaded) == len(ROWS)


def test_a_missing_data_file_raises_a_named_error(tmp_path):
    """Fail loud and say which forms are legal: a silent empty dataset trains on nothing."""
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(tmp_path / "absent.jsonl"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
