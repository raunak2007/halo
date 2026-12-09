#!/usr/bin/env python
"""Build ft-hf's GSM8K data: the training prompts (GSM8K train, deduped against every eval set) and the eval sets
(GSM8K test; GSM-Symbolic main, the fresh-items check), each row ``{id, question, answer}`` with the gold as one number.

    python -m ft.hf_gsm8k.prep --out /ft/data/hf_gsm8k
"""

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset

from ft.dedupe import dedupe

GSM8K = ("openai/gsm8k", "main", "740312add88f781978c0658806c59bc2815b9866")
GSM_SYMBOLIC = ("apple/GSM-Symbolic", "main", "93b5b3758d9d9841ffe81d6cd2ae2b030685b078")
_FINAL = re.compile(r"####\s*(.+?)\s*$")


def gold_number(solution: str) -> str:
    """The value after a GSM-style ``####``, thousands separators dropped; raises on a solution without one."""
    match = _FINAL.search(solution.strip())
    if match is None:
        raise ValueError(f"no '#### <answer>' in solution: {solution[-120:]!r}")
    return match.group(1).replace(",", "").replace("$", "").strip()


def _rows(spec: tuple[str, str, str], split: str, prefix: str, extra: tuple[str, ...] = ()) -> list[dict]:
    name, config, revision = spec
    ds = load_dataset(name, config, split=split, revision=revision)
    return [
        {
            "id": f"{prefix}-{i}",
            "question": r["question"],
            "answer": gold_number(r["answer"]),
            **{k: r[k] for k in extra},
        }
        for i, r in enumerate(ds)
    ]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    train = _rows(GSM8K, "train", "gsm8k-train")
    gsm8k_test = _rows(GSM8K, "test", "gsm8k-test")
    symbolic = _rows(GSM_SYMBOLIC, "test", "gsm-symbolic-main", extra=("original_question",))
    evals = [
        ("gsm8k_test", gsm8k_test, ["question"]),
        ("gsm_symbolic_main", symbolic, ["question"]),
        ("gsm_symbolic_original", symbolic, ["original_question"]),
    ]
    kept, report = dedupe(train, ["question"], evals)

    _write(args.out / "train_prompts.jsonl", kept)
    _write(args.out / "eval" / "gsm8k_test.jsonl", gsm8k_test)
    _write(args.out / "eval" / "gsm_symbolic_main.jsonl", symbolic)
    (args.out / "dedupe_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print("PREP " + json.dumps({k: report[k] for k in ("train_in", "train_out", "dropped", "dropped_by_eval_set")}))


if __name__ == "__main__":
    main()
