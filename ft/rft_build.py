#!/usr/bin/env python
"""Rejection-sampling fine-tuning data: turn ``eval_env.py --save_trajectories`` episodes into SFT conversations,
keeping up to ``--per-question`` distinct correct, untruncated answers per question and, by default, only questions
the sampler solved sometimes but not always.

    python ft/rft_build.py --trajectories /ft/runs/<tag>/seed0.trajectories.jsonl --out /ft/data/<task>/rft_sft.jsonl
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


_REASONING_KEYS = ("thinking", "reasoning_content")


def _clean(message: dict, keep_reasoning: bool = False) -> dict:
    """Role and text only; an empty think block the template writes back on render is cut from the answer. With
    ``keep_reasoning`` an assistant turn keeps the reasoning ``--save_reasoning`` recorded, as ``thinking``."""
    content = message.get("content") or ""
    cleaned = {"role": message["role"], "content": content}
    if message["role"] == "assistant":
        cleaned["content"] = _THINK.sub("", content)
        reasoning = next((message[k] for k in _REASONING_KEYS if message.get(k)), "")
        if keep_reasoning and reasoning.strip():
            cleaned["thinking"] = reasoning.strip()
    return cleaned


def _length(messages: list[dict]) -> int:
    return len(messages[-1]["content"]) + len(messages[-1].get("thinking", ""))


def build_rft_rows(
    episodes: list[dict],
    per_question: int,
    keep_easy: bool,
    keep_reasoning: bool = False,
    shortest: bool = False,
    reasoning_effort: str | None = None,
) -> tuple[list[dict], dict]:
    """Per question, up to ``per_question`` distinct correct answers; ``shortest`` takes the shortest first (reasoning
    included), and ``reasoning_effort`` labels each row for SFT's ``reasoning_effort_field``."""
    by_id: dict[str, list[dict]] = defaultdict(list)
    for ep in episodes:
        by_id[str(ep["id"])].append(ep)
    rows, stats = [], {"questions": len(by_id), "unsolved": 0, "always_solved": 0, "used": 0}
    for qid, eps in by_id.items():
        good = [e for e in eps if e.get("success") and not e.get("truncated") and not e.get("generation_error")]
        if not good:
            stats["unsolved"] += 1
            continue
        if len(good) == len(eps) and not keep_easy:
            stats["always_solved"] += 1
            continue
        candidates = [(ep, [_clean(m, keep_reasoning) for m in ep["messages"]]) for ep in good]
        if shortest:
            candidates.sort(key=lambda pair: _length(pair[1]))
        seen: set[str] = set()
        for ep, messages in candidates:
            if messages[-1]["role"] != "assistant" or messages[-1]["content"] in seen:
                continue
            seen.add(messages[-1]["content"])
            row = {"id": f"{qid}-s{ep['sample_index']}", "messages": messages}
            if reasoning_effort:
                row["reasoning_effort"] = reasoning_effort
            rows.append(row)
            if len(seen) == per_question:
                break
        stats["used"] += 1
    stats["rows"] = len(rows)
    return rows, stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trajectories", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-question", type=int, default=2)
    p.add_argument("--keep-easy", action="store_true", help="Also keep questions every sample solved.")
    p.add_argument(
        "--keep-reasoning", action="store_true", help="Keep each reply's reasoning (needs eval_env --save_reasoning)."
    )
    p.add_argument("--shortest", action="store_true", help="Take each question's shortest correct answers first.")
    p.add_argument("--reasoning-effort", choices=("low", "medium", "high"), help="Label every row with this level.")
    args = p.parse_args()

    episodes = []
    for path in args.trajectories:
        with path.open() as fh:
            episodes += [r for r in map(json.loads, fh) if r.get("type") == "episode"]
    rows, stats = build_rft_rows(
        episodes, args.per_question, args.keep_easy, args.keep_reasoning, args.shortest, args.reasoning_effort
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("RFT " + json.dumps(stats), file=sys.stderr)


if __name__ == "__main__":
    main()
