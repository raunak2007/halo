"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids. Also the
batch encoder a raw-text or chat bake runs, which skips the char offsets a fast tokenizer's ``__call__`` computes."""

from __future__ import annotations

import functools
import hashlib
import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import pyarrow as pa
from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.env import env_flag
from halo.model_loading.deferred_tokenizer import TOKENIZER_RANKS_DIR
from halo.model_loading.early_text_encode import take_early_text_encode
from halo.model_loading.file_parts import find_file_bytes, memory_file
from halo.model_loading.gigatoken_process import (
    GigatokenProcess,
    column_digest,
    find_gigatoken_process,
    kept_strings,
    take_gigatoken_process,
)
from halo.model_loading.patched_gigatoken import load_patched_gigatoken, native_build_running

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

    from halo.model_loading.deferred_tokenizer import AuditedTokenizer

try:
    # gigatoken returns batches as awkward arrays and installs awkward with itself.
    import awkward
    import gigatoken
except ImportError:
    awkward = gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


# What ``__call__`` runs on a fast tokenizer down to its backend's ``encode_batch``; a subclass overriding one of them
# may tokenize differently, so it keeps ``__call__``.
_STOCK_ENCODE_METHODS = ("__call__", "_encode_plus", "set_truncation_and_padding", "_switch_to_input_mode")


def _fast_encode_blocker(tokenizer: Any) -> str | None:
    """Why ``tokenizer`` cannot encode through its backend's ``encode_batch_fast``, or ``None`` when it can."""
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return "the gigatoken backend encodes it"
    if not isinstance(tokenizer, TokenizersBackend):
        return f"{type(tokenizer).__name__} is not a fast (tokenizers) tokenizer"
    overridden = [
        name
        for name in _STOCK_ENCODE_METHODS
        if getattr(type(tokenizer), name, None) is not getattr(TokenizersBackend, name, None)
    ]
    if overridden:
        return f"{type(tokenizer).__name__} overrides {', '.join(overridden)}"
    if not hasattr(tokenizer.backend_tokenizer, "encode_batch_fast"):
        return "the installed tokenizers has no encode_batch_fast"
    return None


def _encode_batch_fast(tokenizer: TokenizersBackend, texts: list[str], add_special_tokens: bool) -> list[list[int]]:
    """``tokenizer(texts, add_special_tokens=add_special_tokens, truncation=False)["input_ids"]``: the backend state
    ``_encode_plus`` sets, then the same Rust encode without the char offsets ``__call__`` computes and drops."""
    tokenizer.set_truncation_and_padding(
        padding_strategy=PaddingStrategy.DO_NOT_PAD,
        truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
        max_length=None,
        stride=0,
        pad_to_multiple_of=None,
        padding_side=None,
    )
    backend = tokenizer.backend_tokenizer
    if backend.encode_special_tokens != tokenizer.split_special_tokens:
        backend.encode_special_tokens = tokenizer.split_special_tokens
    return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=add_special_tokens)]


def _encode_batch_call(tokenizer: PreTrainedTokenizer, texts: list[str], add_special_tokens: bool) -> list[list[int]]:
    # One call per text, as the per-row map made them: a tokenizer outside the fast path may take only a string.
    return [tokenizer(text, add_special_tokens=add_special_tokens, truncation=False)["input_ids"] for text in texts]


def build_batch_encoder(
    tokenizer: PreTrainedTokenizer, *, add_special_tokens: bool = False
) -> Callable[[list[str]], list[list[int]]]:
    """``texts`` → their untruncated ids, as ``tokenizer(text, add_special_tokens=add_special_tokens,
    truncation=False)`` gives each. A stock fast tokenizer encodes through gigatoken where it is installed and gives
    the probes' ids, else through ``encode_batch_fast`` once the backend probes give the same ids both ways; a mismatch
    raises. Any other tokenizer goes through ``__call__``."""
    blocker = _fast_encode_blocker(tokenizer)
    if blocker is not None:
        logger.info("Encoding text through the tokenizer's __call__: %s.", blocker)
        return functools.partial(_encode_batch_call, tokenizer, add_special_tokens=add_special_tokens)
    encode = functools.partial(_encode_batch_fast, tokenizer, add_special_tokens=add_special_tokens)
    probes = _equivalence_probes(tokenizer)
    expected = [_encode_batch_call(tokenizer, [text], add_special_tokens)[0] for text in probes]
    native = _native_batch_encoder(tokenizer, add_special_tokens, probes, expected)
    if native is not None:
        return native
    actual = encode(probes)
    for text, want, got in zip(probes, expected, actual, strict=True):
        if want != got:
            raise ValueError(
                f"encode_batch_fast diverges from the tokenizer's __call__ ({tokenizer.name_or_path}, "
                f"add_special_tokens={add_special_tokens}) on probe {text[:60]!r}: {want[:10]}... != {got[:10]}..."
            )
    return encode


def _encode_offsets_with_eos(
    native: Any, strings: pa.Array, text_offsets: np.ndarray, eos_id: int, threads: int
) -> pa.ChunkedArray | None:
    """``strings``' rows of ids and EOS from the patched extension's one Rust pass over the Arrow buffers. Where the
    extension has the chunked pass, the rows are ``list<int32>``, one Arrow chunk per chunk of the parallel encode,
    over the very buffers the encode wrote (the ids are unchanged; the kit's digest reads any integer width as int64);
    otherwise ``list<int64>`` cut into ``threads`` chunks. ``None`` where ``native`` lacks both passes or the rows
    overflow int32 offsets."""
    data = np.frombuffer(strings.buffers()[2], dtype=np.uint8)
    chunked = getattr(native, "_encode_offsets_with_eos_chunks", None)
    if chunked is not None and (pieces := chunked(text_offsets.astype(np.int64), data, eos_id)) is not None:
        return pa.chunked_array(
            [pa.ListArray.from_arrays(pa.array(offsets), pa.array(values)) for values, offsets in pieces],
            type=pa.list_(pa.int32()),
        )
    if not hasattr(native, "_encode_offsets_with_eos"):
        return None
    built = native._encode_offsets_with_eos(text_offsets.astype(np.int64), data, eos_id)
    if built is None:
        return None
    values, offsets = built
    rows = pa.ListArray.from_arrays(pa.array(offsets), pa.array(values))
    bounds = np.linspace(0, len(rows), max(1, min(threads, len(rows))) + 1).astype(np.int64)
    starts, stops = bounds[:-1], bounds[1:]
    return pa.chunked_array([rows.slice(start, stop - start) for start, stop in zip(starts, stops, strict=True)])


class _GigatokenBatchEncoder:
    """``texts`` → their ids through gigatoken's Rust encoder, one call per text: on one thread that call is many times
    faster than ``encode_batch_fast``, and a map worker runs no Rayon pool of its own. gigatoken's tokenizer does not
    pickle, so the encoder travels to a map worker as the HF tokenizer alone and rebuilds it there on first use."""

    def __init__(
        self, tokenizer: PreTrainedTokenizer, native: Any = None, process: GigatokenProcess | None = None
    ) -> None:
        self._tokenizer = tokenizer
        self._native = native
        self._process = process
        # The probes verified gigatoken under this setting; a tokenizer switched since encodes as ``__call__`` would.
        self._split_special_tokens = tokenizer.split_special_tokens

    def __call__(self, texts: list[str]) -> list[list[int]]:
        if self._tokenizer.split_special_tokens != self._split_special_tokens:
            return _encode_batch_fast(self._tokenizer, texts, add_special_tokens=False)
        native = self._native
        if native is None:
            native = self._native = gigatoken.Tokenizer(self._tokenizer)
        return [native.encode(text).tolist() for text in texts]

    def encode_with_eos(self, texts: list[str], eos_id: int) -> pa.ListArray:
        """``texts`` → one ``list<int64>`` Arrow row each, its ids then ``eos_id``, as ``self(texts)`` with the EOS
        appended gives: built from gigatoken's arrays without a Python int per token."""
        if self._tokenizer.split_special_tokens != self._split_special_tokens:
            rows = _encode_batch_fast(self._tokenizer, texts, add_special_tokens=False)
            return pa.array([[*ids, eos_id] for ids in rows], type=pa.list_(pa.int64()))
        native = self._native
        if native is None:
            native = self._native = gigatoken.Tokenizer(self._tokenizer)
        encoded = [native.encode(text) for text in texts]
        offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
        np.cumsum([len(ids) + 1 for ids in encoded], out=offsets[1:])
        values = np.empty(int(offsets[-1]), dtype=np.int64)
        for start, ids in zip(offsets[:-1], encoded, strict=True):
            values[start : start + len(ids)] = ids
        values[offsets[1:] - 1] = eos_id
        if offsets[-1] < 2**31:
            return pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), pa.array(values))
        return pa.LargeListArray.from_arrays(pa.array(offsets), pa.array(values)).cast(pa.list_(pa.int64()))

    def encode_strings_with_eos(self, strings: pa.Array, eos_id: int, threads: int) -> pa.ChunkedArray:
        """An Arrow string array without nulls → ``encode_with_eos(strings.to_pylist(), eos_id)``'s rows, as one
        chunk per thread: one ``encode_batch`` over the array's own buffers on gigatoken's Rayon pool, with no Python
        string per text, then each chunk's rows assembled on ``threads`` threads."""
        if self._tokenizer.split_special_tokens != self._split_special_tokens or not len(strings):
            return pa.chunked_array([self.encode_with_eos(strings.to_pylist(), eos_id)], type=pa.list_(pa.int64()))
        native = self._native
        if native is None:
            native = self._native = gigatoken.Tokenizer(self._tokenizer)
        width = np.int64 if pa.types.is_large_string(strings.type) else np.int32
        text_offsets = np.frombuffer(strings.buffers()[1], dtype=width)[
            strings.offset : strings.offset + len(strings) + 1
        ]
        if (rows := _encode_offsets_with_eos(native, strings, text_offsets, eos_id, threads)) is not None:
            return rows
        text = awkward.contents.ListOffsetArray(
            awkward.index.Index64(text_offsets.astype(np.int64)),
            awkward.contents.NumpyArray(
                np.frombuffer(strings.buffers()[2], dtype=np.uint8), parameters={"__array__": "char"}
            ),
            parameters={"__array__": "string"},
        )
        layout = awkward.to_layout(native.encode_batch(awkward.Array(text), parallel=True))
        ids_offsets = np.asarray(layout.offsets.data, dtype=np.int64)
        ids = np.asarray(layout.content.data)
        bounds = np.linspace(0, len(strings), max(1, min(threads, len(strings))) + 1).astype(np.int64)

        def chunk(start: int, stop: int) -> pa.ListArray:
            # Row i of the chunk shifts right by i, one EOS slot per earlier row; each row's last slot takes its EOS.
            local = ids_offsets[start : stop + 1]
            offsets = local - local[0] + np.arange(stop - start + 1, dtype=np.int64)
            values = np.full(int(offsets[-1]), eos_id, dtype=np.int64)
            keep = np.ones(len(values), dtype=bool)
            keep[offsets[1:] - 1] = False
            values[keep] = ids[local[0] : local[-1]]
            return pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), pa.array(values))

        with ThreadPoolExecutor(max_workers=len(bounds) - 1) as pool:
            chunks = list(pool.map(chunk, bounds[:-1], bounds[1:]))
        return pa.chunked_array(chunks, type=pa.list_(pa.int64()))

    def encode_column_with_eos(
        self, column: pa.ChunkedArray, source_file: str | None, field: str, eos_id: int, threads: int
    ) -> pa.ChunkedArray:
        """``column``'s non-null, non-empty strings → ``encode_strings_with_eos``'s rows. Where a gigatoken process
        already holds a verified encoder and ``column`` is column ``field`` of the Arrow file ``source_file``, the
        process encodes it there; otherwise, or if it declines, this process does. An encode the load started on the
        column (``source_file`` None for a table it kept in memory) is taken where it matches."""
        if self._native is not None and (early := take_early_text_encode(field)):
            rows = early.take(source_file, column, self._native, eos_id)
            if rows is not None and self._tokenizer.split_special_tokens == self._split_special_tokens:
                return rows
        process, self._process = self._process, None
        if process is not None:
            rows = None
            if source_file is not None and self._tokenizer.split_special_tokens == self._split_special_tokens:
                rows = process.encode_file_column_with_eos(source_file, field, column_digest(column), eos_id, threads)
            process.close()
            if rows is not None:
                return rows
        return self.encode_strings_with_eos(kept_strings(column), eos_id, threads)

    def __reduce__(self):
        return (_rebuild_gigatoken_encoder, (self._tokenizer, self._split_special_tokens))


def _audited_backend(model_dir: str, audited: AuditedTokenizer, extension: ModuleType) -> Any | None:
    """``extension``'s gigatoken backend from the audit's rank file, if it records one and the file is the one it
    records; with the audit's merge pairs when the extension reads them and the file is the one recorded. With the
    audit's encoder tables too, under the same conditions, the backend is built from them and the merge pairs, as the
    audit checked it gives the rank file's encoder, and the rank file is not read. With no rank file, it is built from
    the audit's prebuilt encoder under the same conditions, which the audit checked gives the tokenizer.json build's
    encoder, else from the snapshot's tokenizer.json where :func:`_builds_json_backend` holds for ``extension``."""
    if audited.ranks is None or audited.ranks_scheme is None:
        if (prebuilt := _audited_prebuilt_encoder(audited, extension)) is not None:
            data, reader = prebuilt
            with memory_file(data, audited.prebuilt_encoder) as path:
                return reader(path)
        return _json_backend(model_dir, extension)
    config = str(Path(model_dir) / "tokenizer_config.json")
    pairs = _audited_merge_pairs(audited, extension)
    if pairs is not None and (tables := _audited_encoder_tables(audited, extension)) is not None:
        return extension.BPETokenizer.from_encoder_tables(str(tables), str(pairs), config, audited.ranks_scheme)
    ranks = TOKENIZER_RANKS_DIR / audited.ranks
    if not ranks.is_file() or hashlib.sha256(ranks.read_bytes()).hexdigest() != audited.ranks_sha256:
        return None
    if pairs is not None:
        return extension.BPETokenizer.from_tiktoken_model_with_pairs(
            str(ranks), str(pairs), config, audited.ranks_scheme
        )
    return extension.BPETokenizer.from_tiktoken_model(str(ranks), config, audited.ranks_scheme)


def _builds_json_backend(extension: ModuleType | None) -> bool:
    """Whether ``extension`` is a patched build that loads a tokenizer.json with the GIL released and encodes a
    SentencePiece model on per-thread states with a Rust EOS pass, as gigatoken 0.9.0's own extension does not: its
    SentencePieceTokenizer has ``_encode_offsets_with_eos``."""
    return hasattr(extension, "load_hf_json") and hasattr(
        getattr(extension, "SentencePieceTokenizer", None), "_encode_offsets_with_eos"
    )


def _json_backend(model_dir: str, extension: ModuleType) -> Any | None:
    """``extension``'s backend from the snapshot's tokenizer.json, where :func:`_builds_json_backend` holds for it;
    else ``None``, leaving the build to the installed gigatoken."""
    if not _builds_json_backend(extension):
        return None
    return extension.load_hf_json((Path(model_dir) / "tokenizer.json").read_bytes())


def _audited_merge_pairs(audited: AuditedTokenizer, extension: ModuleType) -> Path | None:
    """The audit's merge-pair file, if it records one, ``extension`` reads it and the file is the one recorded."""
    if audited.merge_pairs is None or not hasattr(extension.BPETokenizer, "from_tiktoken_model_with_pairs"):
        return None
    pairs = TOKENIZER_RANKS_DIR / audited.merge_pairs
    if not pairs.is_file() or hashlib.sha256(pairs.read_bytes()).hexdigest() != audited.merge_pairs_sha256:
        return None
    return pairs


def _audited_encoder_tables(audited: AuditedTokenizer, extension: ModuleType) -> Path | None:
    """The audit's encoder tables file, if it records one, ``extension`` reads it and the file is the one recorded."""
    if audited.encoder_tables is None or not hasattr(extension.BPETokenizer, "from_encoder_tables"):
        return None
    tables = TOKENIZER_RANKS_DIR / audited.encoder_tables
    if not tables.is_file() or hashlib.sha256(tables.read_bytes()).hexdigest() != audited.encoder_tables_sha256:
        return None
    return tables


# Each prebuilt encoder file's magic, with the extension class and constructor that read that kind.
_PREBUILT_READERS = {
    b"HALOBPE1": ("BPETokenizer", "from_bpe_snapshot"),
    b"HALOSPM1": ("SentencePieceTokenizer", "from_sentencepiece_snapshot"),
}


def _prebuilt_reader(extension: ModuleType, magic: bytes) -> Any | None:
    """``extension``'s constructor for a prebuilt encoder file starting with ``magic``; None where it reads none."""
    if (kind := _PREBUILT_READERS.get(magic)) is None:
        return None
    return getattr(getattr(extension, kind[0], None), kind[1], None)


def _audited_prebuilt_encoder(audited: AuditedTokenizer, extension: ModuleType) -> tuple[bytes, Any] | None:
    """The bytes of the audit's prebuilt encoder file, whole or joined from its parts, with ``extension``'s reader of
    its kind (a byte-level BPE or a SentencePiece model), if the audit records one, ``extension`` reads that kind and
    it is the file recorded."""
    if audited.prebuilt_encoder is None:
        return None
    if (data := find_file_bytes(TOKENIZER_RANKS_DIR / audited.prebuilt_encoder)) is None:
        return None
    if (reader := _prebuilt_reader(extension, data[:8])) is None:
        return None
    if hashlib.sha256(data).hexdigest() != audited.prebuilt_encoder_sha256:
        return None
    return data, reader


def build_audited_gigatoken(
    model_dir: str, audited: AuditedTokenizer, extension: ModuleType | None = None
) -> Any | None:
    """gigatoken's encoder of the snapshot in ``model_dir``, if it gives ``audited``'s probe ids; else ``None``.
    ``extension`` (default: the installed gigatoken's) builds it from the audit's rank file, or with none from the
    snapshot's tokenizer.json where the extension is a patched build that does (see :func:`_json_backend`); the patched
    extension's backend is used bare, as ``gigatoken.Tokenizer`` takes only the installed one's, and has the same
    ``encode`` and ``encode_batch``."""
    if gigatoken is None:
        return None
    installed = gigatoken.gigatoken_rs
    try:
        backend = _audited_backend(model_dir, audited, extension or installed)
        if extension not in (None, installed) and backend is not None:
            native = backend
        else:
            native = gigatoken.Tokenizer(backend or model_dir)
        ids = [native.encode(text).tolist() for text in audited.probes]
    except Exception as exc:  # a snapshot gigatoken cannot load leaves the tokenizer to transformers
        logger.info("gigatoken cannot load %s (%s); loading the tokenizer.", model_dir, exc)
        return None
    if not audited.matches_probe_ids(ids):
        logger.info("gigatoken diverges from the audit of %s; loading the tokenizer.", model_dir)
        return None
    return native


def _build_audited_gigatoken_counted(model_dir: str, audited: AuditedTokenizer, extension: ModuleType) -> Any | None:
    with native_build_running():
        return build_audited_gigatoken(model_dir, audited, extension)


def audited_gigatoken_builds_on_a_thread(audited: AuditedTokenizer) -> bool:
    """Whether :func:`start_audited_gigatoken` builds ``audited``'s encoder on a thread rather than in the caller."""
    return gigatoken is not None and _thread_build_extension(audited) is not None


def _thread_build_extension(audited: AuditedTokenizer) -> ModuleType | None:
    """The patched extension, where it builds ``audited``'s encoder with the GIL released: from the audit's rank file,
    or from the snapshot's tokenizer.json where the audit records none and :func:`_builds_json_backend` holds."""
    patched = load_patched_gigatoken(audited.libraries.get("gigatoken", ""))
    if patched is None or not (audited.ranks or _builds_json_backend(patched)):
        return None
    return patched


def start_audited_gigatoken(model_dir: str, audited: AuditedTokenizer) -> Future[Any | None]:
    """:func:`build_audited_gigatoken`'s encoder as a future. Where the patched extension's build releases the GIL (see
    :func:`_thread_build_extension`), it builds on a thread while the caller goes on; otherwise it is built here."""
    patched = _thread_build_extension(audited)
    if gigatoken is None or patched is None:
        built: Future[Any | None] = Future()
        built.set_result(build_audited_gigatoken(model_dir, audited))
        return built
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audited-gigatoken")
    built = pool.submit(_build_audited_gigatoken_counted, model_dir, audited, patched)
    pool.shutdown(wait=False)
    return built


def audited_gigatoken_encoder(tokenizer: PreTrainedTokenizer, native: Any) -> _GigatokenBatchEncoder:
    """The text bake's encoder over ``native``, built by :func:`build_audited_gigatoken` for ``tokenizer``'s audited
    snapshot (see :mod:`halo.model_loading.deferred_tokenizer`)."""
    return _GigatokenBatchEncoder(tokenizer, native=native)


def _rebuild_gigatoken_encoder(tokenizer: PreTrainedTokenizer, split_special_tokens: bool) -> _GigatokenBatchEncoder:
    """Unpickle hook: the encoder in a map worker, its gigatoken tokenizer rebuilt on first use."""
    encoder = _GigatokenBatchEncoder(tokenizer)
    encoder._split_special_tokens = split_special_tokens
    return encoder


def send_gigatoken_probes(tokenizer: PreTrainedTokenizer) -> None:
    """Send the equivalence probes to the gigatoken process started for ``tokenizer``, if any, as soon as the
    tokenizer is loaded: the process answers them before it may prefetch a bake, which they must not run beside."""
    if (process := find_gigatoken_process(tokenizer.name_or_path)) is not None:
        process.send_probes(_equivalence_probes(tokenizer))


def _native_batch_encoder(
    tokenizer: PreTrainedTokenizer, add_special_tokens: bool, probes: list[str], expected: list[list[int]]
) -> _GigatokenBatchEncoder | None:
    """gigatoken's encoder for a stock fast tokenizer, when it is installed and gives ``expected`` on every probe;
    ``None`` keeps ``encode_batch_fast``. It adds no special tokens of its own, so only that bake takes it, and
    ``HALO_NATIVE_TEXT_ENCODE=0`` switches it off."""
    if gigatoken is None or add_special_tokens or not env_flag("HALO_NATIVE_TEXT_ENCODE", default=True):
        return None
    process = take_gigatoken_process(tokenizer.name_or_path)
    if process is not None:
        if process.encode(probes) == expected:
            logger.info("Encoding text through a gigatoken process (ids verified against %s).", tokenizer.name_or_path)
            return _GigatokenBatchEncoder(tokenizer, process=process)
        logger.info(
            "The gigatoken process diverges from %s on the probes; encoding in this process.", tokenizer.name_or_path
        )
        process.close()
    try:
        encoder = _GigatokenBatchEncoder(tokenizer, gigatoken.Tokenizer(tokenizer))
        actual = encoder(probes)
    except Exception as exc:  # a tokenizer gigatoken cannot load keeps the HF encoder
        logger.info(
            "Encoding text through encode_batch_fast: gigatoken cannot load %s (%s).", tokenizer.name_or_path, exc
        )
        return None
    for text, want, got in zip(probes, expected, actual, strict=True):
        if want != got:
            logger.info(
                "Encoding text through encode_batch_fast: gigatoken diverges from %s on probe %r.",
                tokenizer.name_or_path,
                text[:60],
            )
            return None
    logger.info("Encoding text through gigatoken (ids verified against %s).", tokenizer.name_or_path)
    return encoder
