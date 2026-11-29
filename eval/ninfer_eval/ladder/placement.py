"""Placement: choose each family's main-stage levels from a probe of the reference arm.

An item the model always solves or never solves says nothing about a sampler setting. Placement
finds the levels a given model solves about half the time, which is where one trial carries the
most information, and it is what keeps the benchmark free of a ceiling: a stronger model is
simply placed higher on the same ladder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .spec import PlacementSpec
from .stats import LadderFit, fit_ladder


@dataclass(frozen=True)
class Band:
    levels: tuple[int, ...]
    fit: LadderFit | None
    # "placed": the 50% level lies inside the probed range. "extrapolated": it lies above every
    # probed level, so the band rests on the fitted curve alone. "floor": the model fails the
    # lowest level more often than not. "flat": success does not fall with the level in the
    # probe, so no curve could be fitted and the band sits at the highest level still solved.
    status: str


def _spread(candidates: list[int], limit: int) -> tuple[int, ...]:
    """At most `limit` of the candidate levels, evenly spaced and including both ends."""
    if len(candidates) <= limit:
        return tuple(candidates)
    if limit == 1:
        return (candidates[len(candidates) // 2],)
    last = len(candidates) - 1
    return tuple(candidates[round(i * last / (limit - 1))] for i in range(limit))


def choose_band(counts: dict[int, tuple[int, int]], spec: PlacementSpec) -> Band:
    """Pick main-stage levels from probe results `level -> (successes, trials)`."""
    rows = [(level, k, n) for level, (k, n) in sorted(counts.items()) if n > 0]
    if not rows:
        return Band(levels=(1, 2), fit=None, status="floor")
    highest = rows[-1][0]
    fit = fit_ladder(rows)
    level_50 = fit.level_50 if fit is not None else None
    if fit is None or level_50 is None:
        solved = [level for level, k, n in rows if 2 * k >= n]
        if not solved:
            return Band(levels=(1, 2), fit=fit, status="floor")
        return Band(levels=(max(solved), max(solved) + 1), fit=fit, status="flat")
    if level_50 < 1:
        return Band(levels=(1, 2), fit=fit, status="floor")
    upper = max(highest, math.ceil(level_50)) + 1
    candidates = [
        level
        for level in range(1, upper + 1)
        if spec.band_low <= fit.probability(level) <= spec.band_high
    ]
    if len(candidates) < 2:
        base = max(1, math.floor(level_50))
        candidates = [base, base + 1]
    return Band(
        levels=_spread(candidates, spec.max_levels),
        fit=fit,
        status="placed" if level_50 <= highest else "extrapolated",
    )
