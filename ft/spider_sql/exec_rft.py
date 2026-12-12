#!/usr/bin/env python
"""Execution-filtered self-training rows for Spider: every sampled reply to a train question runs against the
question's database, and a query that returns the gold query's rows, written unlike the gold query and the other kept
ones, joins the gold SFT rows unless its question plus SQL overlaps an eval item under prep's dedupe rule. A question no
sample answered keeps extra copies of its gold row.

    python ft/spider_sql/exec_rft.py --trajectories /ft/runs/<tag>/seed0.trajectories.jsonl \\
        --prompts /ft/data/spider_sql/train_prompts.jsonl --sft /ft/data/spider_sql/sft.jsonl \\
        --db-dir /ft/data/spider_sql/spider/database --eval /ft/data/spider_sql/eval/spider_dev.jsonl \\
        --out /ft/data/spider_sql/sft_exec.jsonl --report /ft/data/spider_sql/sft_exec_dedupe_report.json
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ft.dedupe import dedupe
from ft.spider_sql.prep import DEDUPE_FIELDS
from ft.spider_sql.scoring import score_reply
from ft.spider_sql.spider import database_file, normalize_whitespace

_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_SPACED_OPERATOR = re.compile(r"\s*([=<>!,()*])\s*")


def _canonical(sql: str) -> str:
    """``sql`` with case, spacing around operators and a trailing semicolon ignored: two queries that differ only there
    are one variant."""
    return _SPACED_OPERATOR.sub(r"\1", normalize_whitespace(sql).rstrip(";").strip().lower())


def load_replies(paths: list[Path]) -> dict[str, list[str]]:
    """Row id → the final assistant reply of every sample, any leading think block cut."""
    replies: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        with path.open() as fh:
            for episode in map(json.loads, fh):
                if episode.get("type") != "episode" or episode.get("generation_error") or episode.get("truncated"):
                    continue
                said = [m.get("content") or "" for m in episode.get("messages", []) if m["role"] == "assistant"]
                if said:
                    replies[str(episode["id"])].append(_THINK.sub("", said[-1]))
    return replies


def correct_variants(db_file: Path, gold_sql: str, replies: list[str], limit: int) -> tuple[list[str], int]:
    """Up to ``limit`` distinct queries among ``replies`` that return the gold query's rows and are not written as the
    gold query, and how many replies returned those rows at all."""
    seen = {_canonical(gold_sql)}
    variants, correct = [], 0
    for reply in replies:
        score = score_reply(db_file, gold_sql, reply)
        if not score.correct:
            continue
        correct += 1
        key = _canonical(score.predicted_sql)
        if key not in seen and len(variants) < limit:
            seen.add(key)
            variants.append(score.predicted_sql)
    return variants, correct


def _score_question(job: tuple[str, str, str, list[str], int]) -> tuple[str, list[str], int, int]:
    row_id, db_file, gold_sql, replies, limit = job
    variants, correct = correct_variants(Path(db_file), gold_sql, replies, limit)
    return row_id, variants, correct, len(replies)


def _drop_eval_overlaps(
    prompts: list[dict], scored: dict[str, list], eval_rows: list[dict]
) -> tuple[dict[str, list], dict]:
    """``scored`` with every variant whose question plus SQL overlaps an eval item (``ft.dedupe``, on prep's
    ``DEDUPE_FIELDS``) removed, and the dedupe report."""
    candidates = [
        {
            "id": f"{prompt['id']}-x{index}",
            "prompt": prompt["id"],
            "sql": sql,
            "nl_question": prompt["nl_question"],
            "answer": sql,
        }
        for prompt in prompts
        for index, sql in enumerate(scored[prompt["id"]][0])
    ]
    kept, report = dedupe(candidates, DEDUPE_FIELDS, [("spider_dev", eval_rows, DEDUPE_FIELDS)])
    survivors: dict[str, list[str]] = defaultdict(list)
    for row in kept:
        survivors[row["prompt"]].append(row["sql"])
    return {row_id: [survivors.get(row_id, []), *rest] for row_id, (_, *rest) in scored.items()}, report


def build_rows(
    prompts: list[dict],
    sft: dict[str, dict],
    replies: dict[str, list[str]],
    db_dir: Path,
    eval_rows: list[dict],
    per_question: int,
    hard_copies: int,
    workers: int,
) -> tuple[list[dict], dict, dict]:
    """The gold SFT row of every prompt, its execution-correct variants that overlap no eval item, and
    ``hard_copies`` more gold copies for a prompt whose samples all missed; with counts of each kind and the variants'
    dedupe report."""
    jobs = [
        (row["id"], str(database_file(db_dir, row["db_id"])), row["answer"], replies.get(row["id"], []), per_question)
        for row in prompts
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scored = {row_id: rest for row_id, *rest in pool.map(_score_question, jobs, chunksize=16)}
    scored, report = _drop_eval_overlaps(prompts, scored, eval_rows)
    rows: list[dict] = []
    stats = {"questions": len(prompts), "sampled": 0, "solved_sometimes": 0, "solved_always": 0, "never_solved": 0}
    stats |= {"gold_rows": 0, "variant_rows": 0, "hard_copy_rows": 0, "variants_overlapping_eval": report["dropped"]}
    for prompt in prompts:
        gold = sft[prompt["id"]]
        rows.append(gold)
        stats["gold_rows"] += 1
        variants, correct, sampled = scored[prompt["id"]]
        if not sampled:
            continue
        stats["sampled"] += 1
        if correct == 0:
            stats["never_solved"] += 1
            for copy in range(hard_copies):
                rows.append({**gold, "id": f"{prompt['id']}-h{copy}"})
                stats["hard_copy_rows"] += 1
            continue
        stats["solved_always" if correct == sampled else "solved_sometimes"] += 1
        for index, sql in enumerate(variants):
            messages = [*gold["messages"][:-1], {"role": "assistant", "content": sql}]
            rows.append({**gold, "id": f"{prompt['id']}-x{index}", "messages": messages})
            stats["variant_rows"] += 1
    stats["rows"] = len(rows)
    return rows, stats, report


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trajectories", type=Path, nargs="+", required=True)
    p.add_argument("--prompts", type=Path, required=True, help="train_prompts.jsonl: id, db_id and gold answer")
    p.add_argument("--sft", type=Path, required=True, help="the gold SFT rows, keyed by the same ids")
    p.add_argument("--db-dir", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True, help="the eval rows prep wrote (eval/spider_dev.jsonl)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True, help="where the variants' dedupe report goes")
    p.add_argument("--per-question", type=int, default=2, help="Most execution-correct variants kept per question.")
    p.add_argument("--hard-copies", type=int, default=1, help="Extra gold copies for a question no sample answered.")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()

    prompts = _read_jsonl(args.prompts)
    sft = {row["id"]: row for row in _read_jsonl(args.sft)}
    missing = [row["id"] for row in prompts if row["id"] not in sft]
    if missing:
        raise SystemExit(f"{len(missing)} prompts have no gold SFT row in {args.sft}, e.g. {missing[0]}")
    replies = load_replies(args.trajectories)
    rows, stats, report = build_rows(
        prompts, sft, replies, args.db_dir, _read_jsonl(args.eval), args.per_question, args.hard_copies, args.workers
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    args.report.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print("EXEC_RFT " + json.dumps(stats), file=sys.stderr)


if __name__ == "__main__":
    main()
