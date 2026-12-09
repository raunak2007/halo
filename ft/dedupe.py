#!/usr/bin/env python
"""Drop training rows that overlap any eval set: a shared word 13-gram, or a MinHash Jaccard estimate over word 5-gram
shingles at or above a threshold. Writes the kept rows and a JSON report (counts per eval set and rule, every dropped
row with the eval item it matched) whose counts go on the dataset card.

    python ft/dedupe.py --train data/train.jsonl --text-fields question \\
        --eval gsm8k_test=data/eval/gsm8k_test.jsonl:question \\
        --eval gsm_symbolic=data/eval/gsm_symbolic_main.jsonl:question,original_question \\
        --out data/train.dedup.jsonl --report data/dedupe_report.json

Files are JSONL. A field holding a list of messages contributes their ``content``; a list of strings is joined.
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NGRAM = 13
SHINGLE = 5
NUM_PERM = 128
BANDS = 32  # 32 bands x 4 rows: a pair at Jaccard 0.7 shares a band with probability ~0.9999
MINHASH_THRESHOLD = 0.7
_PRIME = (1 << 31) - 1  # keeps a*x + b below 2**62, exact in uint64
_WORD = re.compile(r"[a-z0-9]+")


def normalize_words(text: str) -> list[str]:
    """NFKC, lowercase, punctuation dropped: the word sequence both rules compare."""
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def _flatten(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return _flatten(value.get("content", ""))
    if isinstance(value, Iterable):
        return "\n".join(_flatten(v) for v in value)
    return str(value)


def row_text(row: dict, fields: Sequence[str]) -> str:
    missing = [f for f in fields if f not in row]
    if missing:
        raise KeyError(f"row has no field {missing} (fields: {sorted(row)})")
    return "\n".join(_flatten(row[f]) for f in fields)


def _hash64(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")


def ngrams(words: list[str], n: int) -> set[int]:
    if len(words) < n:
        return {_hash64(" ".join(words))} if words else set()
    return {_hash64(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


@dataclass
class MinHasher:
    seed: int = 0
    a: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.a = rng.integers(1, _PRIME, NUM_PERM, dtype=np.uint64)
        self.b = rng.integers(0, _PRIME, NUM_PERM, dtype=np.uint64)

    def signature(self, shingles: set[int]) -> np.ndarray:
        if not shingles:
            return np.full(NUM_PERM, np.iinfo(np.uint64).max, dtype=np.uint64)
        x = np.fromiter(shingles, dtype=np.uint64, count=len(shingles)) % np.uint64(_PRIME)
        values = (np.outer(x, self.a) + self.b) % np.uint64(_PRIME)
        return values.min(axis=0)


@dataclass
class EvalItem:
    set_name: str
    index: int
    text: str


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def parse_eval_spec(spec: str) -> tuple[str, Path, list[str]]:
    """``name=path:field1,field2`` (``name=`` defaults to the file stem)."""
    name, _, rest = spec.rpartition("=") if "=" in spec.split(":")[0] else ("", "", spec)
    path, _, fields = rest.rpartition(":")
    if not path or not fields:
        raise SystemExit(f"--eval {spec!r}: expected [name=]path.jsonl:field[,field]")
    return name or Path(path).stem, Path(path), fields.split(",")


def dedupe(
    train_rows: list[dict],
    train_fields: Sequence[str],
    evals: list[tuple[str, list[dict], list[str]]],
    threshold: float = MINHASH_THRESHOLD,
) -> tuple[list[dict], dict]:
    """The kept rows and the report. Pure: callers own the files."""
    hasher = MinHasher()
    rows_per_band = NUM_PERM // BANDS
    gram_owner: dict[int, EvalItem] = {}
    buckets: dict[tuple[int, bytes], list[int]] = {}
    items: list[EvalItem] = []
    sigs: list[np.ndarray] = []
    for set_name, rows, fields in evals:
        for i, row in enumerate(rows):
            item = EvalItem(set_name, i, row_text(row, fields))
            words = normalize_words(item.text)
            for g in ngrams(words, NGRAM):
                gram_owner.setdefault(g, item)
            sig = hasher.signature(ngrams(words, SHINGLE))
            for band in range(BANDS):
                key = (band, sig[band * rows_per_band : (band + 1) * rows_per_band].tobytes())
                buckets.setdefault(key, []).append(len(items))
            items.append(item)
            sigs.append(sig)

    kept, dropped = [], []
    for t_index, row in enumerate(train_rows):
        text = row_text(row, train_fields)
        words = normalize_words(text)
        match, rule, score = None, None, None
        for g in ngrams(words, NGRAM):
            if g in gram_owner:
                match, rule, score = gram_owner[g], "ngram13", 1.0
                break
        if match is None:
            sig = hasher.signature(ngrams(words, SHINGLE))
            candidates = {
                c
                for band in range(BANDS)
                for c in buckets.get((band, sig[band * rows_per_band : (band + 1) * rows_per_band].tobytes()), [])
            }
            best = max(candidates, key=lambda c: float(np.mean(sigs[c] == sig)), default=None)
            if best is not None and (est := float(np.mean(sigs[best] == sig))) >= threshold:
                match, rule, score = items[best], "minhash", round(est, 3)
        if match is None:
            kept.append(row)
        else:
            dropped.append(
                {
                    "train_index": t_index,
                    "train_text": text[:300],
                    "eval_set": match.set_name,
                    "eval_index": match.index,
                    "eval_text": match.text[:300],
                    "rule": rule,
                    "score": score,
                }
            )

    per_set: dict[str, dict[str, int]] = {name: {"ngram13": 0, "minhash": 0} for name, _, _ in evals}
    for d in dropped:
        per_set[d["eval_set"]][d["rule"]] += 1
    report = {
        "params": {"ngram": NGRAM, "shingle": SHINGLE, "num_perm": NUM_PERM, "bands": BANDS, "threshold": threshold},
        "train_in": len(train_rows),
        "train_out": len(kept),
        "dropped": len(dropped),
        "eval_sets": {name: len(rows) for name, rows, _ in evals},
        "dropped_by_eval_set": per_set,
        "drops": dropped,
    }
    return kept, report


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--text-fields", required=True, help="Comma-separated train fields compared against the evals.")
    p.add_argument("--eval", action="append", required=True, help="[name=]path.jsonl:field[,field]; repeatable.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=MINHASH_THRESHOLD)
    args = p.parse_args(argv)

    evals = [(name, read_jsonl(path), fields) for name, path, fields in map(parse_eval_spec, args.eval)]
    kept, report = dedupe(read_jsonl(args.train), args.text_fields.split(","), evals, args.threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    args.report.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    summary = {k: report[k] for k in ("train_in", "train_out", "dropped", "dropped_by_eval_set")}
    print("DEDUPE " + json.dumps(summary), file=sys.stderr)


if __name__ == "__main__":
    main()
