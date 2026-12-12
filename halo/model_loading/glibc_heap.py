"""glibc's heap padded and untrimmed for a bake, then back to its defaults.

By default glibc gives the top of its heap back to the OS whenever more than 128 KiB there is free, so threads that
free and regrow large buffers, as gigatoken's do while it builds and encodes, fault the same pages in again. Settings
the environment gives (``MALLOC_TRIM_THRESHOLD_``, ``MALLOC_TOP_PAD_``) are left alone, and other C libraries too."""

from __future__ import annotations

import ctypes
import os
import sys

_M_TRIM_THRESHOLD = -1
_M_TOP_PAD = -2
_PADDED = {_M_TRIM_THRESHOLD: 1 << 30, _M_TOP_PAD: 256 << 20}
_DEFAULTS = {_M_TRIM_THRESHOLD: 128 << 10, _M_TOP_PAD: 0}


def _glibc() -> ctypes.CDLL | None:
    if sys.platform != "linux" or "MALLOC_TRIM_THRESHOLD_" in os.environ or "MALLOC_TOP_PAD_" in os.environ:
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.gnu_get_libc_version  # noqa: B018 (glibc only)
        return libc
    except (OSError, AttributeError):
        return None


def pad_glibc_heap() -> bool:
    """Pad glibc's heap and stop trimming it; whether it did."""
    if (libc := _glibc()) is None:
        return False
    return all(libc.mallopt(option, value) == 1 for option, value in _PADDED.items())


def restore_glibc_heap() -> None:
    """glibc's default trim threshold and top pad again, after :func:`pad_glibc_heap`."""
    if (libc := _glibc()) is not None:
        for option, value in _DEFAULTS.items():
            libc.mallopt(option, value)
