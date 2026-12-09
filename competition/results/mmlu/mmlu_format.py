"""Reply format of an MMLU eval against the base's: letter-first replies, replies cut at the token cap, and accuracy
on the items both runs answer letter-first.

    python competition/results/mmlu/mmlu_format.py mmlu-base.jsonl mmlu-rft-s0.jsonl [mmlu-rft-s1.jsonl ...]

Inputs are the runs' eval_env.py --save_trajectories files. Letter-first: after the empty think block, the reply's
first non-space character is A, B, C or D and the next character is not a letter (or there is none). Length-capped:
the generation stopped at the 512-token cap (stats.length_capped)."""

import json
import re
import sys
from pathlib import Path

THINK = re.compile(r"^\s*<think>.*?</think>", re.S)


def letter_first(reply: str) -> bool:
    text = THINK.sub("", reply).lstrip()
    return bool(text) and text[0] in "ABCD" and (len(text) == 1 or not text[1].isalpha())


def load(path: str) -> dict[int, tuple[bool, bool, bool]]:
    """Item index -> (letter-first, length-capped, correct)."""
    runs = {}
    with Path(path).open() as fh:
        for line in fh:
            episode = json.loads(line)
            if episode.get("type") != "episode" or episode.get("sample_index", 0) != 0:
                continue
            said = [m.get("content") or "" for m in episode["messages"] if m["role"] == "assistant"]
            capped = bool(episode["stats"]["length_capped"])
            runs[episode["index"]] = (letter_first(said[-1] if said else ""), capped, bool(episode["success"]))
    return runs


def accuracy(run: dict, items: list) -> float:
    return 100 * sum(run[i][2] for i in items) / len(items)


def report(run: dict) -> str:
    return (
        f"accuracy {accuracy(run, list(run)):.2f}, letter-first {sum(v[0] for v in run.values())}, "
        f"length-capped {sum(v[1] for v in run.values())}"
    )


def main() -> None:
    base = load(sys.argv[1])
    lines = [f"base: n {len(base)}, {report(base)}"]
    for path in sys.argv[2:]:
        tuned = load(path)
        both = [i for i in base if base[i][0] and tuned[i][0]]
        lines.append(
            f"{Path(path).stem}: {report(tuned)}; both letter-first {len(both)}: "
            f"base {accuracy(base, both):.1f}, tuned {accuracy(tuned, both):.1f}"
        )
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
