"""Small exact-arithmetic statistics used by placement, racing, and the report.

Everything here is deterministic standard-library code so a report is reproducible from its
trial logs without a numerical dependency.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

# Weak ridge on both logistic coefficients. It keeps the fit finite when the levels separate
# successes from failures perfectly (a common outcome of a six-item probe) and is negligible
# against the likelihood once a level holds more than a few trials.
_LOGISTIC_RIDGE = 1e-3
_LOGISTIC_ITERATIONS = 100
_LOGISTIC_TOLERANCE = 1e-9


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; (0, 1) when there are no trials."""
    if trials <= 0:
        return 0.0, 1.0
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile of an ascending sequence, q in [0, 1]."""
    if not sorted_values:
        return math.nan
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass(frozen=True)
class LadderFit:
    """Success probability `sigmoid(intercept + slope * level)` of one arm on one family."""

    intercept: float
    slope: float

    def probability(self, level: float) -> float:
        return _sigmoid(self.intercept + self.slope * level)

    @property
    def level_50(self) -> float | None:
        """Level solved half the time: the family's ceiling-free score. None unless the fitted
        success probability falls with the level, which is what a ladder presupposes."""
        if self.slope >= 0:
            return None
        return -self.intercept / self.slope


def fit_ladder(counts: Sequence[tuple[int, int, int]]) -> LadderFit | None:
    """Fit success against level by ridge-regularized logistic regression.

    `counts` holds (level, successes, trials) rows. Returns None with fewer than two distinct
    levels carrying trials, where slope and intercept are not separately identified.
    """
    rows = [(level, successes, trials) for level, successes, trials in counts if trials > 0]
    if len({level for level, _, _ in rows}) < 2:
        return None
    centre = sum(level * trials for level, _, trials in rows) / sum(t for _, _, t in rows)
    b0 = 0.0
    b1 = 0.0
    for _ in range(_LOGISTIC_ITERATIONS):
        g0 = -_LOGISTIC_RIDGE * b0
        g1 = -_LOGISTIC_RIDGE * b1
        h00 = _LOGISTIC_RIDGE
        h01 = 0.0
        h11 = _LOGISTIC_RIDGE
        for level, successes, trials in rows:
            x = level - centre
            p = _sigmoid(b0 + b1 * x)
            residual = successes - trials * p
            weight = trials * p * (1 - p)
            g0 += residual
            g1 += residual * x
            h00 += weight
            h01 += weight * x
            h11 += weight * x * x
        determinant = h00 * h11 - h01 * h01
        if determinant <= 0:
            return None
        step0 = (h11 * g0 - h01 * g1) / determinant
        step1 = (h00 * g1 - h01 * g0) / determinant
        b0 += step0
        b1 += step1
        if abs(step0) + abs(step1) < _LOGISTIC_TOLERANCE:
            break
    return LadderFit(intercept=b0 - b1 * centre, slope=b1)


def fit_quadratic(
    points: Sequence[tuple[float, float, float]],
) -> tuple[float, float, float] | None:
    """Weighted least-squares `y = c0 + c1 x + c2 x^2` through (x, y, weight) points.

    Returns None with fewer than three distinct x values or a singular system.
    """
    if len({x for x, _, _ in points}) < 3:
        return None
    # Normal equations A c = r for the basis (1, x, x^2), solved by Gauss-Jordan elimination
    # with partial pivoting.
    matrix = [[0.0] * 4 for _ in range(3)]
    for x, y, weight in points:
        basis = (1.0, x, x * x)
        for i in range(3):
            for j in range(3):
                matrix[i][j] += weight * basis[i] * basis[j]
            matrix[i][3] += weight * basis[i] * y
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(matrix[row][column]))
        if abs(matrix[pivot][column]) < 1e-12:
            return None
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        for row in range(3):
            if row != column:
                factor = matrix[row][column] / matrix[column][column]
                for k in range(column, 4):
                    matrix[row][k] -= factor * matrix[column][k]
    return (matrix[0][3] / matrix[0][0], matrix[1][3] / matrix[1][1], matrix[2][3] / matrix[2][2])


def quadratic_argmax(coefficients: tuple[float, float, float], low: float, high: float) -> float:
    """Maximizer of the fitted parabola on [low, high]."""
    c0, c1, c2 = coefficients
    candidates = [low, high]
    if c2 < 0:
        vertex = -c1 / (2 * c2)
        if low < vertex < high:
            candidates.append(vertex)
    return max(candidates, key=lambda x: c0 + c1 * x + c2 * x * x)


class ItemScores:
    """Per-arm correctness of the items of one family, aligned for paired resampling.

    `scores[arm][i]` is 1 or 0 for item `i` of the family, or None when that arm has no trial
    for the item (the arm was eliminated first, or the budget ended).
    """

    def __init__(self, family: str, items: Sequence[str], scores: dict[str, list[int | None]]):
        self.family = family
        self.items = list(items)
        self.scores = scores

    def accuracy(self, arm: str, draw: Sequence[int], paired_with: str | None = None) -> float:
        """Mean score of `arm` over the drawn item indices that it has a trial for.

        With `paired_with`, only items both arms have are counted, which is what makes a
        difference between the two a paired difference. NaN when no drawn item qualifies.
        """
        own = self.scores[arm]
        other = self.scores[paired_with] if paired_with is not None else own
        total = 0
        count = 0
        for index in draw:
            value = own[index]
            if value is not None and other[index] is not None:
                total += value
                count += 1
        return total / count if count else math.nan


def macro_mean(values: Sequence[float]) -> float:
    """Mean over the families that produced a value; NaN when none did."""
    present = [value for value in values if not math.isnan(value)]
    return sum(present) / len(present) if present else math.nan


def resample(families: Sequence[ItemScores], rng: random.Random) -> list[list[int]]:
    """One stratified bootstrap draw: items resampled with replacement within each family."""
    return [
        [rng.randrange(len(family.items)) for _ in family.items] if family.items else []
        for family in families
    ]


def identity_draw(families: Sequence[ItemScores]) -> list[list[int]]:
    return [list(range(len(family.items))) for family in families]


def macro_accuracy(
    families: Sequence[ItemScores],
    arm: str,
    draw: Sequence[Sequence[int]],
    paired_with: str | None = None,
) -> float:
    """Family-balanced accuracy: the mean over families of the arm's accuracy in each."""
    return macro_mean(
        [
            family.accuracy(arm, indices, paired_with)
            for family, indices in zip(families, draw, strict=True)
        ]
    )


@dataclass(frozen=True)
class PairedDifference:
    """Bootstrap summary of `macro(arm) - macro(baseline)` over the items both arms ran."""

    difference: float
    low: float
    high: float
    # Share of bootstrap draws in which the arm scored above the baseline (ties count half).
    probability_better: float


def paired_difference(
    families: Sequence[ItemScores], arm: str, baseline: str, replicates: int, seed: int
) -> PairedDifference:
    def delta(draw: Sequence[Sequence[int]]) -> float:
        return macro_accuracy(families, arm, draw, baseline) - macro_accuracy(
            families, baseline, draw, arm
        )

    rng = random.Random(seed)
    draws = [delta(resample(families, rng)) for _ in range(replicates)]
    valid = sorted(value for value in draws if not math.isnan(value))
    if not valid:
        return PairedDifference(math.nan, math.nan, math.nan, math.nan)
    better = sum(1.0 if value > 0 else 0.5 if value == 0 else 0.0 for value in valid)
    return PairedDifference(
        difference=delta(identity_draw(families)),
        low=percentile(valid, 0.025),
        high=percentile(valid, 0.975),
        probability_better=better / len(valid),
    )
