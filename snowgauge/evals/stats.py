"""Statistics for comparing versions on the same questions."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

RESAMPLES = 10_000


@dataclass(frozen=True)
class Comparison:
    """How a candidate did against a baseline on the same cases. Differences are in percentage points."""

    n: int
    baseline: float
    candidate: float
    difference: float
    low: float  # 95% confidence interval of the difference
    high: float
    fixed: int  # cases only the candidate got right
    broken: int  # cases only the baseline got right
    p: float


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a proportion, in percent. Works for small samples and for 0% and 100%."""
    if n == 0:
        return 0.0, 100.0
    p, z2 = successes / n, z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return 100 * max(0.0, center - half), 100 * min(1.0, center + half)


def mcnemar(fixed: int, broken: int) -> float:
    """Exact two-sided test: are fixed and broken cases equally likely?"""
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(baseline: ArrayLike, candidate: ArrayLike, seed: int = 0) -> Comparison:
    """Paired comparison. Resampling whole cases keeps the pairs together."""
    a, b = np.asarray(baseline, dtype=float), np.asarray(candidate, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not a.size:
        raise ValueError("both versions need results for the same cases")
    delta = b - a
    picks = np.random.default_rng(seed).integers(0, delta.size, size=(RESAMPLES, delta.size))
    low, high = np.percentile(delta[picks].mean(axis=1), [2.5, 97.5])
    fixed, broken = int((delta > 0).sum()), int((delta < 0).sum())
    return Comparison(
        n=delta.size,
        baseline=round(100 * float(a.mean()), 1),
        candidate=round(100 * float(b.mean()), 1),
        difference=round(100 * float(delta.mean()), 1),
        low=round(100 * float(low), 1),
        high=round(100 * float(high), 1),
        fixed=fixed,
        broken=broken,
        p=mcnemar(fixed, broken),
    )


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Adjusts p-values for the number of comparisons, so that ten ablations do not produce a lucky winner."""
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, p * (len(p_values) - rank)))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}
