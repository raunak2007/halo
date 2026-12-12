"""A file shipped in parts reads back as its whole bytes, the committed tokenizer files stay under the per-file
limit, and the patched extension loads from its parts."""

import platform
import sys
from pathlib import Path

import pytest

from halo.model_loading import deferred_tokenizer as dt
from halo.model_loading import file_parts as fp
from halo.model_loading import patched_gigatoken as pg

# The App's copy of a submission leaves out any file over 10 MB.
FILE_LIMIT_BYTES = 10_000_000


def _joined(path: Path) -> bytes:
    return b"".join(part.read_bytes() for part in fp.find_file_parts(path))


def test_a_split_file_reads_back_whole_and_a_rewrite_leaves_no_stale_part(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "PART_BYTES", 4)
    path = tmp_path / "blob.bin"
    assert fp.find_file_parts(path) == []
    fp.save_split_file(path, b"0123456789")
    assert not path.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blob.bin.part0", "blob.bin.part1", "blob.bin.part2"]
    assert _joined(path) == b"0123456789"
    fp.save_split_file(path, b"abcdef")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blob.bin.part0", "blob.bin.part1"]
    assert _joined(path) == b"abcdef"
    fp.save_split_file(path, b"xyz")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blob.bin"]
    assert _joined(path) == b"xyz"


@pytest.mark.skipif(sys.platform != "linux", reason="memfd_create is Linux-only")
def test_a_memory_file_reads_as_its_sources_joined(tmp_path):
    sources = [tmp_path / "a", tmp_path / "b", tmp_path / "empty", tmp_path / "c"]
    for source, data in zip(sources, (b"in ", b"memory", b"", b" file" * 4096), strict=True):
        source.write_bytes(data)
    with fp.memory_file(sources, "probe") as path:
        assert Path(path).read_bytes() == b"in memory" + b" file" * 4096


def test_no_committed_tokenizer_file_passes_the_per_file_limit():
    shipped = [*pg.NATIVE_DIR.iterdir(), *dt.TOKENIZER_RANKS_DIR.iterdir()]
    assert shipped
    assert [p.name for p in shipped if p.stat().st_size > FILE_LIMIT_BYTES] == []


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "x86_64",
    reason="the patched gigatoken extension is built for Linux x86-64",
)
def test_the_patched_extension_loads_from_its_parts():
    assert not pg.PATCHED_GIGATOKEN_FILE.exists()
    assert len(fp.find_file_parts(pg.PATCHED_GIGATOKEN_FILE)) > 1
    pg.load_patched_gigatoken.cache_clear()
    module = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    assert module is not None and hasattr(module, "SentencePieceTokenizer")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
