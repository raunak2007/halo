"""A file shipped in parts reads back as its whole bytes, the committed patched extension and prebuilt encoder stay
under the per-file limit, and both load from their parts."""

import hashlib
import json
import platform
import sys
import types
from pathlib import Path

import pytest

from halo.model_loading import deferred_tokenizer as dt
from halo.model_loading import file_parts as fp
from halo.model_loading import patched_gigatoken as pg
from halo.model_loading import tokenizer_backend as tb

# The App's copy of a submission leaves out any file over 10 MB.
FILE_LIMIT_BYTES = 10_000_000


def test_a_split_file_reads_back_whole_and_a_rewrite_leaves_no_stale_part(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "PART_BYTES", 4)
    path = tmp_path / "blob.bin"
    assert fp.find_file_bytes(path) is None
    fp.save_split_file(path, b"0123456789")
    assert not path.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blob.bin.part0", "blob.bin.part1", "blob.bin.part2"]
    assert fp.find_file_bytes(path) == b"0123456789"
    fp.save_split_file(path, b"abcdef")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blob.bin.part0", "blob.bin.part1"]
    assert fp.find_file_bytes(path) == b"abcdef"
    fp.save_split_file(path, b"xyz")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blob.bin"]
    assert fp.find_file_bytes(path) == b"xyz"


@pytest.mark.skipif(sys.platform != "linux", reason="memfd_create is Linux-only")
def test_a_memory_file_reads_as_its_bytes():
    with fp.memory_file(b"in memory", "probe") as path:
        assert Path(path).read_bytes() == b"in memory"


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
    assert fp.find_file_bytes(pg.PATCHED_GIGATOKEN_FILE) is not None
    pg.load_patched_gigatoken.cache_clear()
    module = pg.load_patched_gigatoken(pg.PATCHED_FROM_VERSION)
    assert module is not None and hasattr(module, "SentencePieceTokenizer")


class _Reader:
    @staticmethod
    def from_sentencepiece_snapshot(path):
        return ("read", Path(path).read_bytes())


def test_a_prebuilt_encoder_in_parts_reads_as_the_recorded_file(tmp_path, monkeypatch):
    monkeypatch.setattr(tb, "TOKENIZER_RANKS_DIR", tmp_path)
    monkeypatch.setattr(fp, "PART_BYTES", 5)
    content = b"HALOSPM1 split into parts"
    fp.save_split_file(tmp_path / "snapshot.spm", content)
    assert not (tmp_path / "snapshot.spm").exists()
    audited = types.SimpleNamespace(
        ranks=None, prebuilt_encoder="snapshot.spm", prebuilt_encoder_sha256=hashlib.sha256(content).hexdigest()
    )
    reading = types.SimpleNamespace(SentencePieceTokenizer=_Reader)
    assert tb._audited_backend("unused", audited, reading) == ("read", content)
    # A missing part changes the bytes, so the recorded digest refuses them.
    (tmp_path / "snapshot.spm.part2").unlink()
    assert tb._audited_prebuilt_encoder(audited, reading) is None


def test_the_shipped_gemma_snapshot_joins_to_its_recorded_digest():
    audits = json.loads(dt.AUDITED_TOKENIZERS_FILE.read_text())
    entries = [entry for entry in audits.values() if entry.get("prebuilt_encoder")]
    assert entries
    for entry in entries:
        data = fp.find_file_bytes(dt.TOKENIZER_RANKS_DIR / entry["prebuilt_encoder"])
        assert data is not None and hashlib.sha256(data).hexdigest() == entry["prebuilt_encoder_sha256"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
