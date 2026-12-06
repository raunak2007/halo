"""A tokenizer from an audited snapshot, standing in for itself until something needs more than its recorded facts.

An audited snapshot is a set of tokenizer files with the transformers, tokenizers and gigatoken versions under which
its ids were recorded from the loaded tokenizer (``audited_tokenizers.json``); a raw-text bake then needs only its EOS
id and a gigatoken encoder that gives the recorded probe ids. Any other use loads it as ``load_tokenizer`` would."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from halo.model_loading.glibc_heap import restore_glibc_heap

AUDITED_TOKENIZERS_FILE = Path(__file__).with_name("audited_tokenizers.json")
AUDITED_LIBRARIES = ("transformers", "tokenizers", "gigatoken")
# Files of a snapshot that no tokenizer reads: weights, at any size.
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".h5", ".msgpack", ".onnx", ".ckpt")


@dataclass(frozen=True)
class AuditedTokenizer:
    """What a raw-text bake needs of a tokenizer, recorded from the loaded tokenizer of the snapshot ``snapshot``."""

    snapshot: str
    libraries: dict[str, str]
    tokenizer_class: str
    eos_token: str
    eos_token_id: int
    pad_token: str | None
    length: int
    probes: list[str]
    probe_ids_sha256: str

    def matches_probe_ids(self, ids: list[list[int]] | None) -> bool:
        """Whether ``ids`` are the recorded tokenizer's ids of ``probes``, one list per probe."""
        return ids is not None and probe_ids_sha256(ids) == self.probe_ids_sha256


def probe_ids_sha256(ids: list[list[int]]) -> str:
    return hashlib.sha256(json.dumps([list(map(int, row)) for row in ids]).encode()).hexdigest()


def snapshot_sha256(model_dir: str | Path) -> str | None:
    """sha256 over the names and contents of the files in ``model_dir`` other than weights; ``None`` if it is not a
    local directory."""
    root = Path(model_dir)
    if not root.is_dir():
        return None
    files = sorted(path for path in root.iterdir() if path.is_file() and not path.name.endswith(_WEIGHT_SUFFIXES))
    with ThreadPoolExecutor(max_workers=max(1, len(files))) as pool:
        digests = list(pool.map(lambda path: hashlib.sha256(path.read_bytes()).hexdigest(), files))
    joined = "".join(f"{path.name}\0{digest}\n" for path, digest in zip(files, digests, strict=True))
    return hashlib.sha256(joined.encode()).hexdigest()


def installed_libraries() -> dict[str, str]:
    """The installed versions of ``AUDITED_LIBRARIES``, one missing as ``""``."""
    versions = {}
    for name in AUDITED_LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = ""
    return versions


def find_audited_tokenizer(model_dir: str | Path) -> AuditedTokenizer | None:
    """The audit of the snapshot in ``model_dir`` under the installed libraries; ``None`` if it has none."""
    digest = snapshot_sha256(model_dir)
    if digest is None:
        return None
    entry = json.loads(AUDITED_TOKENIZERS_FILE.read_text()).get(digest)
    if entry is None:
        return None
    audited = AuditedTokenizer(snapshot=digest, **entry)
    return audited if audited.libraries == installed_libraries() else None


class DeferredTokenizer:
    """Stands in for ``load()``'s tokenizer, whose snapshot is ``audited``: its EOS and pad tokens, EOS id, length and
    name come from the audit, and ``native`` is a gigatoken encoder checked on the audit's probes; anything else loads
    the tokenizer once and hands every access to it, ``isinstance`` included. ``type()`` tells the stand-in apart."""

    def __init__(self, name_or_path: str, audited: AuditedTokenizer, native: Any, load: Callable[[], Any]):
        object.__setattr__(self, "name_or_path", name_or_path)
        object.__setattr__(self, "audited", audited)
        object.__setattr__(self, "native", native)
        object.__setattr__(self, "eos_token", audited.eos_token)
        object.__setattr__(self, "eos_token_id", audited.eos_token_id)
        object.__setattr__(self, "pad_token", audited.pad_token)
        object.__setattr__(self, "split_special_tokens", False)  # recorded with the default, as loaded
        object.__setattr__(self, "_load", load)
        object.__setattr__(self, "_loaded", None)

    def materialize(self) -> Any:
        """The loaded tokenizer, loaded on first call."""
        if self._loaded is None:
            restore_glibc_heap()  # padded for a bake that this use is not
            object.__setattr__(self, "_loaded", self._load())
        return self._loaded

    @property
    def __class__(self) -> type:  # type: ignore[override]
        return type(self.materialize())

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_load", "_loaded"):
            raise AttributeError(name)
        return getattr(self.materialize(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.materialize(), name, value)

    def __len__(self) -> int:
        return self.audited.length if self._loaded is None else len(self._loaded)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.materialize()(*args, **kwargs)

    def __reduce__(self) -> str | tuple[Any, ...]:
        return self.materialize().__reduce__()


def resolve_deferred_tokenizer(tokenizer: Any) -> Any:
    """``tokenizer`` itself, or the loaded tokenizer a :class:`DeferredTokenizer` stands in for."""
    return tokenizer.materialize() if type(tokenizer) is DeferredTokenizer else tokenizer


def record_audited_tokenizer(tokenizer: Any, model_dir: str | Path, probes: list[str]) -> dict[str, Any]:
    """The ``audited_tokenizers.json`` entry of the snapshot in ``model_dir``, ``tokenizer`` loaded from it and checked
    by the caller: its facts and its own ids of ``probes`` under the installed libraries."""
    ids = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in probes]
    audited = AuditedTokenizer(
        snapshot=snapshot_sha256(model_dir) or "",
        libraries=installed_libraries(),
        tokenizer_class=type(tokenizer).__name__,
        eos_token=tokenizer.eos_token,
        eos_token_id=tokenizer.eos_token_id,
        pad_token=tokenizer.pad_token,
        length=len(tokenizer),
        probes=list(probes),
        probe_ids_sha256=probe_ids_sha256(ids),
    )
    entry = asdict(audited)
    return {entry.pop("snapshot"): entry}
