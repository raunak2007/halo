#!/usr/bin/env python
"""Execution accuracy of an ``eval_env.py --save_trajectories`` run on Spider dev: each episode's last reply is scored
against its row's gold SQL on the row's database. Writes ``execution.jsonl`` (per item) and ``execution_summary.json``
beside the trajectories; with ``--base`` (another run's ``execution.jsonl``), the summary adds the paired difference.

    python ft/spider_sql/score.py --trajectories /ft/runs/<tag>/seed0.trajectories.jsonl \\
        --eval /ft/data/spider_sql/eval/spider_dev.jsonl --db-dir /ft/data/spider_sql/spider/database \\
        [--base /ft/runs/<base tag>/execution.jsonl]
"""

import argparse
import json
import re
from pathlib import Path

from ft.spider_sql.report import execution_accuracy, paired_difference
from ft.spider_sql.scoring import Score, score_reply
from ft.spider_sql.spider import database_file

_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def last_replies(trajectories: Path) -> dict[str, str]:
    """Row id → the final assistant message of its first sample, any leading think block cut."""
    replies: dict[str, str] = {}
    with trajectories.open() as fh:
        for episode in map(json.loads, fh):
            if episode.get("type") != "episode" or episode.get("sample_index", 0) != 0:
                continue
            said = [m.get("content") or "" for m in episode.get("messages", []) if m["role"] == "assistant"]
            replies[str(episode["id"])] = _THINK.sub("", said[-1]) if said else ""
    return replies


def score_run(replies: dict[str, str], rows: list[dict], db_dir: Path) -> list[dict]:
    """One record per eval row, in the eval file's order; a row with no episode scores wrong."""
    records = []
    for row in rows:
        reply = replies.get(row["id"])
        score = (
            Score(False, "", "no episode for this row")
            if reply is None
            else score_reply(database_file(db_dir, row["db_id"]), row["answer"], reply)
        )
        records.append(
            {
                "id": row["id"],
                "db_id": row["db_id"],
                "gold": row["answer"],
                "reply": reply,
                "predicted": score.predicted_sql,
                "correct": score.correct,
                "error": score.error,
            }
        )
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trajectories", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True, dest="eval_rows")
    p.add_argument("--db-dir", type=Path, required=True)
    p.add_argument("--base", type=Path, default=None)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.eval_rows.open()]
    records = score_run(last_replies(args.trajectories), rows, args.db_dir)
    out = args.trajectories.parent
    with (out / "execution.jsonl").open("w") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    correct = [r["correct"] for r in records]
    summary: dict[str, object] = {
        "n": len(records),
        "execution_accuracy": execution_accuracy(correct),
        "no_query": sum(r["predicted"] == "" for r in records),
        "missing": sum(r["reply"] is None for r in records),
    }
    if args.base is not None:
        base = {r["id"]: r["correct"] for r in map(json.loads, args.base.open())}
        summary["vs_base"] = paired_difference([base[r["id"]] for r in records], correct)
    (out / "execution_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SPIDER_EX " + json.dumps(summary))


if __name__ == "__main__":
    main()
