"""A tokenizer from an audited snapshot, standing in for itself until something needs more than its recorded facts.

An audited snapshot is a set of tokenizer files with the transformers, tokenizers and gigatoken versions under which
its ids were recorded from the loaded tokenizer (``audited_tokenizers.json``); a raw-text bake then needs only its EOS
id and a gigatoken encoder that gives the recorded probe ids. Any other use loads it as ``load_tokenizer`` would."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from halo.model_loading.glibc_heap import restore_glibc_heap
from halo.model_loading.patched_gigatoken import installed_version

AUDITED_TOKENIZERS_FILE = Path(__file__).with_name("audited_tokenizers.json")
# Rank files gigatoken loads an audited byte-level BPE from in place of its tokenizer.json, named by the snapshot.
TOKENIZER_RANKS_DIR = Path(__file__).with_name("tokenizer_ranks")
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
    # A rank file under TOKENIZER_RANKS_DIR and the gigatoken pretokenizer scheme that, with the snapshot's
    # tokenizer_config.json, load the same encoder as its tokenizer.json, faster; None loads the tokenizer.json.
    ranks: str | None = None
    ranks_sha256: str | None = None
    ranks_scheme: str | None = None
    # Each rank's merge pair, under TOKENIZER_RANKS_DIR: Halo's gigatoken extension reads the merge table from it in
    # place of rebuilding it from the ranks; None, or an extension without it, rebuilds it.
    merge_pairs: str | None = None
    merge_pairs_sha256: str | None = None
    # The rank file's tokens decoded with the short-cache seed they give, under TOKENIZER_RANKS_DIR: with the merge
    # pairs, Halo's gigatoken extension builds the same encoder from it without reading the rank file; None, or an
    # extension without it, reads the rank file.
    encoder_tables: str | None = None
    encoder_tables_sha256: str | None = None
    # The snapshot's added tokens as a tokenizer_config.json's `added_tokens_decoder`, under TOKENIZER_RANKS_DIR, for a
    # snapshot whose own tokenizer_config.json leaves them to its tokenizer.json: gigatoken's rank-file builds read
    # the added tokens from the config they are given, which is this file in place of the snapshot's where recorded.
    added_tokens: str | None = None
    added_tokens_sha256: str | None = None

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
        digests = list(pool.map(_file_sha256, files))
    joined = "".join(f"{path.name}\0{digest}\n" for path, digest in zip(files, digests, strict=True))
    return hashlib.sha256(joined.encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    """sha256 of the file at ``path``, read in blocks into one buffer: reading an 11 MB tokenizer.json whole into fresh
    memory cost more than hashing it, in a process that has not yet touched that much memory."""
    digest = hashlib.sha256()
    block = bytearray(1 << 20)
    view = memoryview(block)
    with path.open("rb", buffering=0) as file:
        while read := file.readinto(block):
            digest.update(view[:read])
    return digest.hexdigest()


def installed_libraries() -> dict[str, str]:
    """The installed versions of ``AUDITED_LIBRARIES``, one missing as ``""``."""
    return {name: installed_version(name) for name in AUDITED_LIBRARIES}


def sole_installed_audit() -> AuditedTokenizer | None:
    """The one audit recorded under the installed libraries, if there is exactly one: the only audit any snapshot can
    match, so its encoder can start building while the snapshot is hashed. ``None`` if there are none or several."""
    installed = installed_libraries()
    entries = [
        AuditedTokenizer(snapshot=digest, **entry)
        for digest, entry in json.loads(AUDITED_TOKENIZERS_FILE.read_text()).items()
        if entry.get("libraries") == installed
    ]
    return entries[0] if len(entries) == 1 else None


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


# The stand-in's own state, never handed to the loaded tokenizer.
_OWN_ATTRIBUTES = ("_load", "_load_unaudited", "_loaded", "_native", "_audit")
# What the stand-in serves from its audit without loading the tokenizer, once the snapshot is known to be the audit's.
_AUDITED_FACTS = ("audited", "eos_token", "eos_token_id", "pad_token", "split_special_tokens")


class DeferredTokenizer:
    """Stands in for ``load()``'s tokenizer, whose snapshot is ``audited``: its EOS and pad tokens, EOS id, length and
    name come from the audit, and ``native`` gives a gigatoken encoder checked on the audit's probes, or ``None``;
    anything else loads the tokenizer once and hands every access to it, ``isinstance`` included. ``type()`` tells the
    stand-in apart.

    ``audited`` may be a future of the snapshot's audit, its hash still running: then each fact, the encoder and the
    load wait for it, and a snapshot it finds no audit for (``None``) serves no fact and no encoder, and loads by
    ``load_unaudited`` on first use, as a snapshot never audited loads."""

    def __init__(
        self,
        name_or_path: str,
        audited: AuditedTokenizer | Future[AuditedTokenizer | None],
        native: Future[Any],
        load: Callable[[], Any],
        load_unaudited: Callable[[], Any] | None = None,
    ):
        known = not isinstance(audited, Future)
        if known:
            future: Future[AuditedTokenizer | None] = Future()
            future.set_result(audited)
            audited = future
        object.__setattr__(self, "name_or_path", name_or_path)
        object.__setattr__(self, "_audit", audited)
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "_load", load)
        object.__setattr__(self, "_load_unaudited", load_unaudited or load)
        object.__setattr__(self, "_loaded", None)
        if known:  # a pending hash is never joined here, done or not: whatever needs the audit joins it
            self.confirmed_audit()

    def confirmed_audit(self) -> AuditedTokenizer | None:
        """The snapshot's audit once its hash is done, its facts then served by the stand-in; ``None`` if the snapshot
        has none. A hash that raised raises here."""
        audited = self._audit.result()
        if audited is not None and "audited" not in self.__dict__:
            object.__setattr__(self, "eos_token", audited.eos_token)
            object.__setattr__(self, "eos_token_id", audited.eos_token_id)
            object.__setattr__(self, "pad_token", audited.pad_token)
            object.__setattr__(self, "split_special_tokens", False)  # recorded with the default, as loaded
            object.__setattr__(self, "audited", audited)  # last: its presence says the facts are set
        return audited

    def native_encoder(self) -> Any | None:
        """The checked gigatoken encoder once its build is done; ``None`` if gigatoken diverged or failed, or the
        snapshot is not the audit's."""
        return self._native.result() if self.confirmed_audit() is not None else None

    def materialize(self) -> Any:
        """The loaded tokenizer, loaded on first call."""
        if self._loaded is None:
            load = self._load if self.confirmed_audit() is not None else self._load_unaudited
            restore_glibc_heap()  # padded for a bake that this use is not
            object.__setattr__(self, "_loaded", load())
        return self._loaded

    @property
    def __class__(self) -> type:  # type: ignore[override]
        return type(self.materialize())

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in _OWN_ATTRIBUTES:
            raise AttributeError(name)
        if name in _AUDITED_FACTS and self.confirmed_audit() is not None:
            return self.__dict__[name]
        return getattr(self.materialize(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.materialize(), name, value)

    def __len__(self) -> int:
        if self._loaded is None and (audited := self.confirmed_audit()) is not None:
            return audited.length
        return len(self.materialize())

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


def _byte_level_decoder() -> dict[str, int]:
    """The byte-level BPE alphabet back to bytes: the printable bytes as themselves, the others shifted past 255."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    shifted = [byte for byte in range(256) if byte not in printable]
    return {chr(b): b for b in printable} | {chr(256 + i): b for i, b in enumerate(shifted)}


def added_tokens_config(snapshot: str | Path) -> bytes | None:
    """A tokenizer_config.json holding only the snapshot's added tokens as ``added_tokens_decoder``, built from its
    tokenizer.json, for a snapshot whose own tokenizer_config.json lacks some of them (gigatoken's rank-file builds
    take the added tokens from that config alone); ``None`` where the snapshot's config already lists every one."""
    root = Path(snapshot)
    added = json.loads((root / "tokenizer.json").read_text()).get("added_tokens") or []
    listed = json.loads((root / "tokenizer_config.json").read_text()).get("added_tokens_decoder") or {}
    wanted = {str(token["id"]): token for token in sorted(added, key=lambda token: token["id"])}
    if all(listed.get(key, {}).get("content") == token["content"] for key, token in wanted.items()):
        return None
    decoder = {key: {name: value for name, value in token.items() if name != "id"} for key, token in wanted.items()}
    return (json.dumps({"added_tokens_decoder": decoder}, indent=1, ensure_ascii=False) + "\n").encode()


def byte_level_rank_file(snapshot: str | Path) -> bytes:
    """The snapshot's byte-level BPE vocabulary as tiktoken rank lines: each token's bytes in base64, then its id. An
    added token numbered among the ranks (below the last id that is not an added token's, as Mistral's and Nemotron's
    specials at ids 0-999) gets an empty row, ``" {id}"``, which Halo's gigatoken extension fills with the added token
    at load; an id below that bound that is neither a rank nor an added token raises."""
    tokenizer = json.loads((Path(snapshot) / "tokenizer.json").read_text())
    model = tokenizer["model"]
    if model.get("type") != "BPE" or not isinstance(model.get("vocab"), dict):
        raise ValueError("a rank file needs a BPE tokenizer.json with a vocabulary map")
    added = {token["id"] for token in tokenizer.get("added_tokens") or []}
    by_id = {rank: token for token, rank in model["vocab"].items()}
    last_rank = max((rank for rank in by_id if rank not in added), default=-1)
    decoder = _byte_level_decoder()
    lines = []
    for rank in sorted(set(by_id) | {rank for rank in added if rank < last_rank}):
        if rank < last_rank and rank in added:
            lines.append(f" {rank}")
            continue
        token = by_id[rank]
        if any(char not in decoder for char in token):
            raise ValueError(f"token {token!r} is not byte-level")
        lines.append(f"{base64.b64encode(bytes(decoder[char] for char in token)).decode()} {rank}")
    if (gap := next((i for i, line in enumerate(lines) if not line.endswith(f" {i}")), None)) is not None:
        raise ValueError(f"id {gap} is neither a rank nor an added token: a rank file needs dense ids")
    return ("\n".join(lines) + "\n").encode()


def rank_file_holes(ranks: bytes) -> int:
    """How many rows of a rank file :func:`byte_level_rank_file` left empty for added tokens."""
    return sum(1 for line in ranks.splitlines() if line.startswith(b" "))
