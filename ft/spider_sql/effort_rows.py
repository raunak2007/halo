#!/usr/bin/env python
"""Spider's SFT rows with a ``reasoning_effort`` column, for a chat template that states the thinking effort in the
prompt (Inkling 2's): the recipe's ``reasoning_effort_field`` names it, so each row renders the effort line the eval's
server writes from ``--default-chat-template-kwargs``.

    python -m ft.spider_sql.effort_rows --out /ft/data/spider_sql [--effort none]
"""

import argparse
import json
from pathlib import Path


def add_effort(rows: list[dict], effort: str) -> list[dict]:
    return [{**row, "reasoning_effort": effort} for row in rows]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True, help="the Spider prep's output directory, which holds sft.jsonl")
    p.add_argument("--effort", default="none")
    args = p.parse_args()
    rows = [json.loads(line) for line in (args.out / "sft.jsonl").read_text().splitlines() if line]
    target = args.out / f"sft_effort_{args.effort}.jsonl"
    target.write_text("".join(json.dumps(row) + "\n" for row in add_effort(rows, args.effort)))
    print(f"{len(rows)} rows -> {target}")


if __name__ == "__main__":
    main()
