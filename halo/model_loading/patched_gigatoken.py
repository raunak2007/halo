"""gigatoken 0.9.0's Rust extension rebuilt so ``BPETokenizer.from_tiktoken_model`` releases the GIL, letting an audited
snapshot's encoder build on a thread beside the sample load (``_native/build_halo_gigatoken.sh`` applies
``_native/halo-gigatoken-0.9.0.patch`` to the sdist in the Halo image). The module is renamed, so it loads beside the
installed gigatoken, and is used only on Linux x86-64 with the gigatoken release it was built from;
``HALO_PATCHED_GIGATOKEN=0`` switches it off."""

from __future__ import annotations

import functools
import importlib.machinery
import importlib.metadata
import importlib.util
import logging
import platform
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from halo.env import env_flag
from halo.model_loading.file_parts import find_file_bytes, memory_file

logger = logging.getLogger(__name__)

NATIVE_DIR = Path(__file__).with_name("_native")
PATCHED_GIGATOKEN_FILE = NATIVE_DIR / "halo_gigatoken_rs.abi3.so"
# The gigatoken release the extension was built from: the audit's gigatoken version must be this one.
PATCHED_FROM_VERSION = "0.9.0"

_running_builds = 0
_running_builds_lock = threading.Lock()


@contextmanager
def native_build_running() -> Iterator[None]:
    """Counts an encoder build on a thread of its own while the block runs (see :func:`get_running_native_builds`)."""
    global _running_builds
    with _running_builds_lock:
        _running_builds += 1
    try:
        yield
    finally:
        with _running_builds_lock:
            _running_builds -= 1


def get_running_native_builds() -> int:
    """How many encoder builds run on threads of their own now: a CPU-wide decode leaves each one a CPU, as a build
    sharing every CPU with the decode threads finished well after them."""
    return _running_builds


_load_lock = threading.Lock()


def load_patched_gigatoken(installed_version: str) -> ModuleType | None:
    """The patched extension, if it applies to gigatoken ``installed_version`` on this machine and loads; else None.
    Loaded once, under a lock: a PyO3 module initializes only once per process, so a second load racing the first
    would fail and could leave None cached."""
    with _load_lock:
        return _load_patched_gigatoken(installed_version)


@functools.cache
def installed_version(name: str) -> str:
    """The installed version of distribution ``name``, ``""`` if it is not installed. Looked up once per process: a
    lookup scans every installed distribution, and the audited bake's path asks for the same few before its build."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def native_extension() -> ModuleType | None:
    """The patched extension for the installed gigatoken, if one is installed and the extension applies to it."""
    installed = installed_version("gigatoken")
    return load_patched_gigatoken(installed) if installed else None


@functools.cache
def _load_patched_gigatoken(installed_version: str) -> ModuleType | None:
    if (
        installed_version != PATCHED_FROM_VERSION
        or sys.platform != "linux"
        or platform.machine() != "x86_64"
        or not env_flag("HALO_PATCHED_GIGATOKEN", default=True)
        or (data := find_file_bytes(PATCHED_GIGATOKEN_FILE)) is None
    ):
        return None
    try:
        with memory_file(data, PATCHED_GIGATOKEN_FILE.name) as path:
            loader = importlib.machinery.ExtensionFileLoader("halo_gigatoken_rs", path)
            spec = importlib.util.spec_from_file_location("halo_gigatoken_rs", path, loader=loader)
            assert spec is not None
            module = importlib.util.module_from_spec(spec)
            loader.exec_module(module)
    except Exception as exc:  # an image whose glibc or CPU the build does not run on keeps the installed gigatoken
        logger.info("The patched gigatoken extension does not load (%s); building on this thread.", exc)
        return None
    return module


load_patched_gigatoken.cache_clear = _load_patched_gigatoken.cache_clear  # type: ignore[attr-defined]
