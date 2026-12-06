#!/usr/bin/env python
"""Record a tokenizer snapshot in halo/model_loading/audited_tokenizers.json, so a raw-text bake skips loading it.

The snapshot is audited under the installed transformers, tokenizers and gigatoken: its loaded tokenizer must be a
stock fast tokenizer, and gigatoken must give its ids on Halo's equivalence probes and on every text of the Parquet
files given. The entry records the facts a raw-text bake reads and the tokenizer's ids of the probes. With
``--ranks-scheme``, a byte-level BPE's vocabulary is also written as a tiktoken rank file that gigatoken loads, with
that pretokenizer scheme, in about half the time of its tokenizer.json; it is recorded only if it gives the same ids.

Usage:
    python scripts/before_training/audit_tokenizer.py <snapshot dir> --texts <file.parquet> [...] [--column text]
        [--ranks-scheme qwen2]
"""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from halo.model_loading.deferred_tokenizer import (
    AUDITED_TOKENIZERS_FILE,
    TOKENIZER_RANKS_DIR,
    byte_level_rank_file,
    record_audited_tokenizer,
)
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
    for text in texts:
        want = tokenizer(text, add_special_tokens=False)["input_ids"]
        for name, encoder in (("gigatoken", native), ("its rank file", ranked)):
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
    entries.update(entry)
    AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"audited {args.snapshot} on {len(texts)} texts: {next(iter(entry))}")


if __name__ == "__main__":
    main()
