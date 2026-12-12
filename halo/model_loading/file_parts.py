"""Files Halo ships split into parts (``<name>.part0``, ``<name>.part1``, ...) of at most ``PART_BYTES`` each, so that
no committed file passes a 10 MB per-file limit, and joined back into an in-memory file."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

PART_BYTES = 9_000_000


def _part_path(path: Path, index: int) -> Path:
    return path.with_name(f"{path.name}.part{index}")


def find_file_parts(path: Path) -> list[Path]:
    """``[path]`` where it is there, else its parts in order; empty if neither is there."""
    if path.is_file():
        return [path]
    parts: list[Path] = []
    while (part := _part_path(path, len(parts))).is_file():
        parts.append(part)
    return parts


def find_file_bytes(path: Path) -> bytes | None:
    """``path``'s bytes, read whole where it is there, else joined from its parts; None if neither is there."""
    parts = find_file_parts(path)
    return b"".join(part.read_bytes() for part in parts) if parts else None


def save_split_file(path: Path, data: bytes) -> None:
    """Writes ``data`` to ``path`` whole if it fits in one part, else as ``path``'s parts; removes what the other form
    left there."""
    count = -(-len(data) // PART_BYTES)
    if count <= 1:
        path.write_bytes(data)
        count = 0
    else:
        path.unlink(missing_ok=True)
        for index in range(count):
            _part_path(path, index).write_bytes(data[index * PART_BYTES : (index + 1) * PART_BYTES])
    while (stale := _part_path(path, count)).is_file():
        stale.unlink()
        count += 1


def _send_file(fd: int, source: Path) -> None:
    with open(source, "rb") as file:
        size, sent = os.fstat(file.fileno()).st_size, 0
        while sent < size:
            if not (count := os.sendfile(fd, file.fileno(), sent, size - sent)):
                raise OSError(f"{source} ended after {sent} of its {size} bytes")
            sent += count


@contextmanager
def memory_file(content: bytes | list[Path], name: str) -> Iterator[str]:
    """A path that reads as ``content`` while the block runs: an anonymous in-memory file (Linux ``memfd_create``)
    holding the bytes given, or the files given joined in order, which the kernel copies in (``sendfile``), for a reader
    that takes a path, such as ``dlopen``. A shared library loaded from it stays mapped after the block."""
    fd = os.memfd_create(name, os.MFD_CLOEXEC)
    try:
        if isinstance(content, bytes):
            with os.fdopen(os.dup(fd), "wb") as out:
                out.write(content)
        else:
            for source in content:
                _send_file(fd, source)
        yield f"/proc/self/fd/{fd}"
    finally:
        os.close(fd)
