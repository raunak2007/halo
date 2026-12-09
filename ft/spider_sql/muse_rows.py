#!/usr/bin/env python
"""ft-meta's Spider SFT rows: ``sft.jsonl`` (from ``ft.spider_sql.prep``) with the system turn every row and the eval
send to Muse Glimmer, which states the reasoning strength itself. Muse Glimmer's template appends "Reasoning strength:
high." to a system turn that names none, so the level is fixed in the text that trains and that the server renders,
with no template variable to keep in step. The SFT targets carry no reasoning, so the level is the lowest one.

    python -m ft.spider_sql.muse_rows --out /ft/data/spider_sql    # <out>/sft.jsonl -> <out>/sft_muse.jsonl
"""

import argparse
import json
from pathlib import Path

from ft.spider_sql.spider import SYSTEM_PROMPT

MUSE_SYSTEM_PROMPT = f"{SYSTEM_PROMPT}\n\nReasoning strength: low."


def with_system(row: dict, system: str = MUSE_SYSTEM_PROMPT) -> dict:
    """The row with its system turn's text replaced; a row with no system turn raises, as every prep row has one."""
    messages = [dict(m) for m in row["messages"]]
    if messages[0]["role"] != "system":
        raise ValueError(f"row {row.get('id')} has no system turn")
    messages[0]["content"] = system
    return {**row, "messages": messages}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in (args.out / "sft.jsonl").read_text().splitlines() if line.strip()]
    with (args.out / "sft_muse.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(with_system(row), ensure_ascii=False) + "\n")
    print(f"MUSE rows {len(rows)} -> {args.out / 'sft_muse.jsonl'}")


if __name__ == "__main__":
    main()
