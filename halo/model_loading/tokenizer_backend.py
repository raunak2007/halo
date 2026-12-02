"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids. Also the
batch encoder a raw-text or chat bake runs, which skips the char offsets a fast tokenizer's ``__call__`` computes."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, get_args

from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy
from transformers.tokenization_utils_tokenizers import TokenizersBackend

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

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
    truncation=False)`` gives each. A stock fast tokenizer encodes through ``encode_batch_fast`` once the backend
    probes give the same ids both ways; a mismatch raises. Any other tokenizer goes through ``__call__``."""
    blocker = _fast_encode_blocker(tokenizer)
    if blocker is not None:
        logger.info("Encoding text through the tokenizer's __call__: %s.", blocker)
        return functools.partial(_encode_batch_call, tokenizer, add_special_tokens=add_special_tokens)
    encode = functools.partial(_encode_batch_fast, tokenizer, add_special_tokens=add_special_tokens)
    probes = _equivalence_probes(tokenizer)
    expected = [_encode_batch_call(tokenizer, [text], add_special_tokens)[0] for text in probes]
    actual = encode(probes)
    for text, want, got in zip(probes, expected, actual, strict=True):
        if want != got:
            raise ValueError(
                f"encode_batch_fast diverges from the tokenizer's __call__ ({tokenizer.name_or_path}, "
                f"add_special_tokens={add_special_tokens}) on probe {text[:60]!r}: {want[:10]}... != {got[:10]}..."
            )
    return encode
