#!/usr/bin/env python
"""Record a tokenizer snapshot in halo/model_loading/audited_tokenizers.json, so a raw-text bake skips loading it.

The snapshot is audited under the installed transformers, tokenizers and gigatoken: its loaded tokenizer must be a
stock fast tokenizer, and gigatoken must give its ids on Halo's equivalence probes and on every text of the Parquet
files given. The entry records the facts a raw-text bake reads and the tokenizer's ids of the probes. With
``--ranks-scheme``, a byte-level BPE's vocabulary is also written as a tiktoken rank file that gigatoken loads, with
that pretokenizer scheme, in about half the time of its tokenizer.json; it is recorded only if it gives the same ids.
Where Halo's gigatoken extension loads, each rank's merge pair is written beside it, which that extension reads in
place of rebuilding the merge table; it is recorded only if its encoder gives the rank file's ids on every text.
Where that extension reads them, the rank file's decoded tokens and the short-cache seed they give are written beside
it as encoder tables, which with the merge pairs build the same encoder without reading the rank file; they are
recorded only if that encoder has the paired build's seed state and gives the rank file's ids on every text.
Without ``--ranks-scheme``, where that extension writes it, the encoder it builds from the tokenizer.json (a
byte-level BPE or a SentencePiece model) is written out whole as a prebuilt encoder, which it builds the same encoder
from without parsing the vocabulary or the merges; it is recorded only if that encoder has the tokenizer.json build's
state and gives the tokenizer's ids on every text.

Usage:
    python scripts/before_training/audit_tokenizer.py <snapshot dir> --texts <file.parquet> [...] [--column text]
        [--ranks-scheme qwen2]
"""

import argparse
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from halo.model_loading.deferred_tokenizer import (
    AUDITED_TOKENIZERS_FILE,
    TOKENIZER_RANKS_DIR,
    byte_level_rank_file,
    record_audited_tokenizer,
)
from halo.model_loading.file_parts import save_split_file
from halo.model_loading.patched_gigatoken import load_patched_gigatoken
from halo.model_loading.tokenizer_backend import _equivalence_probes, _fast_encode_blocker, gigatoken


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("snapshot", help="local directory of the tokenizer files")
    parser.add_argument("--texts", nargs="+", required=True, help="Parquet files whose texts gigatoken must match")
    parser.add_argument("--column", default="text")
    parser.add_argument("--limit", type=int, default=20000, help="texts per file")
    parser.add_argument("--ranks-scheme", help="gigatoken pretokenizer scheme for a rank file, for example qwen2")
    args = parser.parse_args()

    if gigatoken is None:
        raise SystemExit("gigatoken is not installed")
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot)
    if tokenizer.pad_token is None:  # as load_tokenizer guarantees one
        tokenizer.pad_token = tokenizer.eos_token
    if (blocker := _fast_encode_blocker(tokenizer)) is not None or tokenizer.split_special_tokens:
        raise SystemExit(f"not a stock fast tokenizer: {blocker or 'split_special_tokens is set'}")
    native = gigatoken.Tokenizer(args.snapshot)  # as the bake builds it
    probes = _equivalence_probes(tokenizer)
    texts = list(probes)
    for path in args.texts:
        column = pq.read_table(path, columns=[args.column]).column(args.column)
        texts += [text for text in column.to_pylist()[: args.limit] if text]
    ranked = None
    if args.ranks_scheme:
        ranks = byte_level_rank_file(args.snapshot)
        TOKENIZER_RANKS_DIR.mkdir(exist_ok=True)
        staged = TOKENIZER_RANKS_DIR / "staged.tiktoken"
        staged.write_bytes(ranks)
        config = str(Path(args.snapshot) / "tokenizer_config.json")
        ranked = gigatoken.gigatoken_rs.BPETokenizer.from_tiktoken_model(str(staged), config, args.ranks_scheme)
    prebuilt = None if args.ranks_scheme else _prebuilt_encoder(args.snapshot)
    prebuilt_encoder = prebuilt[1] if prebuilt is not None else None
    for text in texts:
        want = tokenizer(text, add_special_tokens=False)["input_ids"]
        for name, encoder in (
            ("gigatoken", native),
            ("its rank file", ranked),
            ("its prebuilt encoder", prebuilt_encoder),
        ):
            if encoder is not None and (got := encoder.encode(text).tolist()) != want:
                raise SystemExit(f"{name} diverges on {text[:80]!r}: {want[:10]}... != {got[:10]}...")
    entries = json.loads(AUDITED_TOKENIZERS_FILE.read_text()) if AUDITED_TOKENIZERS_FILE.exists() else {}
    entry = record_audited_tokenizer(tokenizer, args.snapshot, probes)
    if ranked is not None:
        (snapshot_digest,) = entry
        name = f"{snapshot_digest}.tiktoken"
        staged.rename(TOKENIZER_RANKS_DIR / name)
        digest = hashlib.sha256(ranks).hexdigest()
        entry[snapshot_digest] |= {"ranks": name, "ranks_sha256": digest, "ranks_scheme": args.ranks_scheme}
        if (pairs := _merge_pairs(TOKENIZER_RANKS_DIR / name, config, args.ranks_scheme, ranked, texts)) is not None:
            pairs_name = f"{snapshot_digest}.pairs"
            (TOKENIZER_RANKS_DIR / pairs_name).write_bytes(pairs)
            entry[snapshot_digest] |= {
                "merge_pairs": pairs_name,
                "merge_pairs_sha256": hashlib.sha256(pairs).hexdigest(),
            }
            tables = _encoder_tables(
                TOKENIZER_RANKS_DIR / name, TOKENIZER_RANKS_DIR / pairs_name, config, args.ranks_scheme, ranked, texts
            )
            if tables is not None:
                tables_name = f"{snapshot_digest}.tables"
                (TOKENIZER_RANKS_DIR / tables_name).write_bytes(tables)
                entry[snapshot_digest] |= {
                    "encoder_tables": tables_name,
                    "encoder_tables_sha256": hashlib.sha256(tables).hexdigest(),
                }
    if prebuilt is not None:
        (snapshot_digest,) = entry
        prebuilt_name = f"{snapshot_digest}.{'bpe' if prebuilt[0][:8] == b'HALOBPE1' else 'spm'}"
        TOKENIZER_RANKS_DIR.mkdir(exist_ok=True)
        save_split_file(TOKENIZER_RANKS_DIR / prebuilt_name, prebuilt[0])
        entry[snapshot_digest] |= {
            "prebuilt_encoder": prebuilt_name,
            "prebuilt_encoder_sha256": hashlib.sha256(prebuilt[0]).hexdigest(),
        }
    entries.update(entry)
    AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"audited {args.snapshot} on {len(texts)} texts: {next(iter(entry))}")


def _merge_pairs(ranks: Path, config: str, scheme: str, ranked, texts: list[str]) -> bytes | None:
    """Each rank's merge pair as Halo's gigatoken extension writes them, if it loads here, checked to build an encoder
    that gives ``ranked``'s ids on every text; None without the extension."""
    extension = load_patched_gigatoken(version("gigatoken"))
    if extension is None or not hasattr(extension.BPETokenizer, "from_tiktoken_model_with_pairs"):
        return None
    count = sum(1 for line in ranks.read_bytes().splitlines() if line.strip())
    pairs = extension.BPETokenizer.from_tiktoken_model(str(ranks), config, scheme)._merge_pairs()[: count * 8]
    with tempfile.NamedTemporaryFile(suffix=".pairs") as staged:
        staged.write(pairs)
        staged.flush()
        paired = extension.BPETokenizer.from_tiktoken_model_with_pairs(str(ranks), staged.name, config, scheme)
    for text in texts:
        if paired.encode(text).tolist() != ranked.encode(text).tolist():
            raise SystemExit(f"the merge pairs diverge from the rank file on {text[:80]!r}")
    return pairs


def _encoder_tables(ranks: Path, pairs: Path, config: str, scheme: str, ranked, texts: list[str]) -> bytes | None:
    """The rank file's tokens and short-cache seed as Halo's gigatoken extension writes them, if it reads them,
    checked to build an encoder with the paired build's seed state and merge pairs that gives ``ranked``'s ids on
    every text; None without such an extension."""
    extension = load_patched_gigatoken(version("gigatoken"))
    if extension is None or not hasattr(extension.BPETokenizer, "from_encoder_tables"):
        return None
    count = sum(1 for line in ranks.read_bytes().splitlines() if line.strip())
    paired = extension.BPETokenizer.from_tiktoken_model_with_pairs(str(ranks), str(pairs), config, scheme)
    tables = paired._encoder_tables(count)
    with tempfile.NamedTemporaryFile(suffix=".tables") as staged:
        staged.write(tables)
        staged.flush()
        built = extension.BPETokenizer.from_encoder_tables(staged.name, str(pairs), config, scheme)
    if built._seed_state_digest() != paired._seed_state_digest() or built._merge_pairs() != paired._merge_pairs():
        raise SystemExit("the encoder tables build another seed state or merge table than the rank file")
    for text in texts:
        if built.encode(text).tolist() != ranked.encode(text).tolist():
            raise SystemExit(f"the encoder tables diverge from the rank file on {text[:80]!r}")
    return tables


def _prebuilt_encoder(snapshot: str):
    """The encoder Halo's gigatoken extension builds from ``snapshot``'s tokenizer.json, written out whole, with the
    encoder that extension builds back from that file, if it writes that kind here: a byte-level BPE's (checked to
    have the json build's seed state and to write the same file again) or a SentencePiece model's (checked to have
    the json build's model digest). None without such an extension."""
    extension = load_patched_gigatoken(version("gigatoken"))
    if extension is None:
        return None
    data = (Path(snapshot) / "tokenizer.json").read_bytes()
    built = extension.load_hf_json(data)
    if isinstance(built, extension.BPETokenizer) and hasattr(extension.BPETokenizer, "from_bpe_snapshot"):
        prebuilt, read, suffix = built._bpe_snapshot(), extension.BPETokenizer.from_bpe_snapshot, ".bpe"
    elif hasattr(extension, "_sentencepiece_snapshot") and hasattr(
        extension.SentencePieceTokenizer, "from_sentencepiece_snapshot"
    ):
        prebuilt, suffix = extension._sentencepiece_snapshot(data), ".spm"
        read = extension.SentencePieceTokenizer.from_sentencepiece_snapshot
    else:
        return None
    with tempfile.NamedTemporaryFile(suffix=suffix) as staged:
        staged.write(prebuilt)
        staged.flush()
        rebuilt = read(staged.name)
    if suffix == ".bpe":
        if rebuilt._seed_state_digest() != built._seed_state_digest() or rebuilt._bpe_snapshot() != prebuilt:
            raise SystemExit("the prebuilt encoder builds another seed state or merge table than the tokenizer.json")
    elif rebuilt._state_digest() != built._state_digest():
        raise SystemExit("the prebuilt SentencePiece model differs from the tokenizer.json build")
    return prebuilt, rebuilt


if __name__ == "__main__":
    main()
