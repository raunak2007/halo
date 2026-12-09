"""Paired comparison of two eval runs on the same problems: accuracy of each, an exact McNemar test and a bootstrap CI.

Reads two ``eval_env.py --save_trajectories`` files (or several seeds per side, averaged per problem), scores each
problem by its mean success over the side's samples, and compares on the problems both sides scored. Prints JSON.

Usage: ``python ft/paired_eval.py --base base_s0.jsonl [...] --tuned tuned_s0.jsonl [...]``."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterable

BOOTSTRAP_RESAMPLES = 10000


def per_problem_accuracy(episodes: Iterable[dict]) -> dict[str, float]:
    """Mean success per problem id over the episodes; a generation error is left out, as eval_env's report does."""
    hits: dict[str, list[float]] = defaultdict(list)
    for e in episodes:
        if e.get("type") != "episode" or e.get("generation_error") or e.get("success") is None:
            continue
        hits[str(e["id"])].append(1.0 if e["success"] else 0.0)
    return {k: sum(v) / len(v) for k, v in hits.items()}


def mcnemar_exact(base_only: int, tuned_only: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = base_only + tuned_only
    if n == 0:
        return 1.0
    k = min(base_only, tuned_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(base: dict[str, float], tuned: dict[str, float], seed: int = 0) -> dict:
    """Accuracies, their difference with a 95% paired-bootstrap CI, and McNemar on the per-problem majority."""
    ids = sorted(base.keys() & tuned.keys())
    if not ids:
        raise ValueError("the two runs share no problem id")
    diffs = [tuned[i] - base[i] for i in ids]
    rng = random.Random(seed)
    boots = sorted(
        sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(BOOTSTRAP_RESAMPLES)
    )
    base_only = sum(1 for i in ids if base[i] > 0.5 >= tuned[i])
    tuned_only = sum(1 for i in ids if tuned[i] > 0.5 >= base[i])
    return {
        "problems": len(ids),
        "base_accuracy": sum(base[i] for i in ids) / len(ids),
        "tuned_accuracy": sum(tuned[i] for i in ids) / len(ids),
        "difference": sum(diffs) / len(diffs),
        "difference_ci95": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]],
        "discordant": {"base_only": base_only, "tuned_only": tuned_only},
        "mcnemar_p": mcnemar_exact(base_only, tuned_only),
    }


def _read(paths: list[str]) -> Iterable[dict]:
    for path in paths:
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", nargs="+", required=True)
    parser.add_argument("--tuned", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = compare(per_problem_accuracy(_read(args.base)), per_problem_accuracy(_read(args.tuned)), args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
