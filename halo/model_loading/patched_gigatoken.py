"""gigatoken 0.9.0's Rust extension rebuilt so ``BPETokenizer.from_tiktoken_model`` releases the GIL, letting an audited
snapshot's encoder build on a thread beside the sample load (``_native/build_halo_gigatoken.sh`` applies
``_native/halo-gigatoken-0.9.0.patch`` to the sdist in the Halo image). The module is renamed, so it loads beside the
installed gigatoken, and is used only on Linux x86-64 with the gigatoken release it was built from;
``HALO_PATCHED_GIGATOKEN=0`` switches it off."""

from __future__ import annotations

import functools
import importlib.util
import logging
import platform
import sys
from pathlib import Path
from types import ModuleType

from halo.env import env_flag

logger = logging.getLogger(__name__)

NATIVE_DIR = Path(__file__).with_name("_native")
PATCHED_GIGATOKEN_FILE = NATIVE_DIR / "halo_gigatoken_rs.abi3.so"
# The gigatoken release the extension was built from: the audit's gigatoken version must be this one.
PATCHED_FROM_VERSION = "0.9.0"


@functools.cache
def load_patched_gigatoken(installed_version: str) -> ModuleType | None:
    """The patched extension, if it applies to gigatoken ``installed_version`` on this machine and loads; else None."""
    if (
        installed_version != PATCHED_FROM_VERSION
        or sys.platform != "linux"
        or platform.machine() != "x86_64"
        or not env_flag("HALO_PATCHED_GIGATOKEN", default=True)
        or not PATCHED_GIGATOKEN_FILE.is_file()
    ):
        return None
    try:
        spec = importlib.util.spec_from_file_location("halo_gigatoken_rs", PATCHED_GIGATOKEN_FILE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # an image whose glibc or CPU the build does not run on keeps the installed gigatoken
        logger.info("The patched gigatoken extension does not load (%s); building on this thread.", exc)
        return None
    return module
