import math
import random
import unittest

from ninfer_eval.ladder.placement import choose_band
from ninfer_eval.ladder.spec import PlacementSpec
from ninfer_eval.ladder.stats import (
    ItemScores,
    fit_ladder,
    fit_quadratic,
    paired_difference,
    quadratic_argmax,
    wilson_interval,
)


def _binomial_rows(level_50, slope, levels, trials, seed):
    rng = random.Random(seed)
    rows = []
    for level in levels:
        p = 1.0 / (1.0 + math.exp(-slope * (level_50 - level)))
        rows.append((level, sum(rng.random() < p for _ in range(trials)), trials))
    return rows


class StatsTest(unittest.TestCase):
    def test_wilson_interval_matches_reference_values(self):
        low, high = wilson_interval(8, 10)
        self.assertAlmostEqual(low, 0.4902, places=3)
        self.assertAlmostEqual(high, 0.9433, places=3)
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))

    def test_fit_ladder_recovers_the_half_success_level(self):
        fit = fit_ladder(_binomial_rows(6.3, 0.9, range(1, 13), 400, seed=3))
        self.assertAlmostEqual(fit.level_50, 6.3, delta=0.2)
        self.assertAlmostEqual(fit.slope, -0.9, delta=0.1)

    def test_fit_ladder_stays_finite_under_perfect_separation(self):
        fit = fit_ladder([(1, 6, 6), (3, 6, 6), (5, 0, 6), (7, 0, 6)])
        self.assertTrue(3 < fit.level_50 < 5)

    def test_fit_ladder_needs_two_levels(self):
        self.assertIsNone(fit_ladder([(4, 3, 6)]))

    def test_quadratic_fit_and_argmax(self):
        points = [(x, 3.0 - 2.0 * (x - 0.4) ** 2, 1.0) for x in (-1.0, 0.0, 0.5, 1.0)]
        fit = fit_quadratic(points)
        self.assertAlmostEqual(quadratic_argmax(fit, -1.0, 1.0), 0.4, places=9)
        self.assertEqual(quadratic_argmax((0.0, 1.0, 1.0), -1.0, 1.0), 1.0)
        self.assertIsNone(fit_quadratic(points[:2]))

    def test_paired_difference_uses_common_items_only(self):
        # Arm b is right on 30 of the 40 items both arms ran and arm a on 10 of them; a also
        # holds 40 easy items b never saw, which must not count in its favour.
        table = ItemScores(
            "f",
            [f"i{i}" for i in range(80)],
            {
                "a": [1] * 10 + [0] * 30 + [1] * 40,
                "b": [1] * 30 + [0] * 10 + [None] * 40,
            },
        )
        result = paired_difference([table], "a", "b", replicates=400, seed=1)
        self.assertAlmostEqual(result.difference, -0.5)
        self.assertLess(result.high, 0.0)
        self.assertLess(result.probability_better, 0.01)


class PlacementTest(unittest.TestCase):
    def test_band_brackets_the_half_success_level(self):
        counts = {
            level: (k, n) for level, k, n in _binomial_rows(6.4, 0.7, range(1, 12, 2), 200, seed=5)
        }
        band = choose_band(counts, PlacementSpec())
        self.assertEqual(band.status, "placed")
        self.assertLessEqual(len(band.levels), 4)
        self.assertLessEqual(band.levels[0], 6)
        self.assertGreaterEqual(band.levels[-1], 7)
        for level in band.levels:
            self.assertTrue(0.2 < band.fit.probability(level) < 0.8)

    def test_floor_ceiling_and_flat_probes(self):
        spec = PlacementSpec()
        self.assertEqual(choose_band({1: (0, 6), 3: (0, 6)}, spec).status, "floor")
        self.assertEqual(choose_band({1: (0, 6), 3: (0, 6)}, spec).levels, (1, 2))
        solved = choose_band({1: (6, 6), 3: (6, 6), 5: (6, 6)}, spec)
        self.assertEqual((solved.status, solved.levels), ("flat", (5, 6)))
        rising = choose_band({1: (6, 6), 3: (5, 6), 5: (4, 6)}, spec)
        self.assertEqual(rising.status, "extrapolated")
        self.assertGreater(rising.fit.level_50, 5)
        self.assertGreater(rising.levels[-1], 5)


if __name__ == "__main__":
    unittest.main()
