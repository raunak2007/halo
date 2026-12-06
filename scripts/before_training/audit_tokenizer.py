#!/usr/bin/env python
"""Record a tokenizer snapshot in halo/model_loading/audited_tokenizers.json, so a raw-text bake skips loading it.

The snapshot is audited under the installed transformers, tokenizers and gigatoken: its loaded tokenizer must be a
stock fast tokenizer, and gigatoken must give its ids on Halo's equivalence probes and on every text of the Parquet
files given. The entry records the facts a raw-text bake reads and the tokenizer's ids of the probes.

Usage:
    python scripts/before_training/audit_tokenizer.py <snapshot dir> --texts <file.parquet> [...] [--column text]
"""

import argparse
import json

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from halo.model_loading.deferred_tokenizer import AUDITED_TOKENIZERS_FILE, record_audited_tokenizer
from halo.model_loading.tokenizer_backend import _equivalence_probes, _fast_encode_blocker, gigatoken


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("snapshot", help="local directory of the tokenizer files")
    parser.add_argument("--texts", nargs="+", required=True, help="Parquet files whose texts gigatoken must match")
    parser.add_argument("--column", default="text")
    parser.add_argument("--limit", type=int, default=20000, help="texts per file")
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
    for text in texts:
        want = tokenizer(text, add_special_tokens=False)["input_ids"]
        got = native.encode(text).tolist()
        if want != got:
            raise SystemExit(f"gigatoken diverges on {text[:80]!r}: {want[:10]}... != {got[:10]}...")
    entries = json.loads(AUDITED_TOKENIZERS_FILE.read_text()) if AUDITED_TOKENIZERS_FILE.exists() else {}
    entry = record_audited_tokenizer(tokenizer, args.snapshot, probes)
    entries.update(entry)
    AUDITED_TOKENIZERS_FILE.write_text(json.dumps(entries, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"audited {args.snapshot} on {len(texts)} texts: {next(iter(entry))}")


if __name__ == "__main__":
    main()
