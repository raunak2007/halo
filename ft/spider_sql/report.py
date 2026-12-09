"""Execution accuracy of one eval run, and the paired difference of two runs on the same items with a bootstrap
confidence interval."""

from __future__ import annotations

import random
from collections.abc import Sequence

BOOTSTRAP_RESAMPLES = 10_000


def execution_accuracy(correct: Sequence[bool]) -> float:
    return sum(correct) / len(correct)


def paired_difference(base: Sequence[bool], tuned: Sequence[bool], seed: int = 0) -> dict[str, float]:
    """``tuned`` minus ``base`` accuracy over the same items in the same order, with the 95% bootstrap interval of
    the difference (items resampled with replacement)."""
    if len(base) != len(tuned):
        raise ValueError(f"paired runs need the same items: {len(base)} base vs {len(tuned)} tuned")
    deltas = [int(t) - int(b) for b, t in zip(base, tuned, strict=True)]
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(BOOTSTRAP_RESAMPLES))
    return {
        "difference": sum(deltas) / n,
        "ci_low": means[int(0.025 * BOOTSTRAP_RESAMPLES)],
        "ci_high": means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1],
        "tuned_only": sum(d > 0 for d in deltas),
        "base_only": sum(d < 0 for d in deltas),
    }
