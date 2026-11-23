import math
import unittest
from pathlib import Path

from ninfer_eval.ladder.report import JobData, build_report, render_markdown


def _job(temperatures, outcomes, levels=(4,)):
    """A one-family job from planted outcomes.

    `temperatures` maps each arm to its temperature. `outcomes[arm]` lists the arm's results in
    item order, True or False, with None where the arm has no trial for the item. Item `i` sits
    at `levels[i % len(levels)]`.
    """
    rows = []
    for arm, results in outcomes.items():
        for index, correct in enumerate(results):
            if correct is None:
                continue
            rows.append(
                {
                    "status": "ok",
                    "stage": "main",
                    "item": f"mult/{index:04d}",
                    "digest": f"{index:016x}",
                    "family": "mult",
                    "level": levels[index % len(levels)],
                    "arm": arm,
                    "correct": correct,
                    "parsed": "1",
                    "concurrency": 1,
                    "completion_tokens": 100,
                }
            )
    spec = {
        "arms": [{"id": arm, "body": {"temperature": t}} for arm, t in temperatures.items()],
        "reference_arm": next(iter(temperatures)),
        "concurrency": 1,
        "seed": 1,
        "families": [{"name": "mult", "external": False}],
    }
    return JobData("job", Path("unused"), spec, {}, rows, [], {}, [])


class TemperatureAnalysisTest(unittest.TestCase):
    def test_eliminated_arm_is_compared_on_the_items_it_ran(self):
        # The first 100 items are the hard ones. `t05` was eliminated after them and matches
        # `t10` on every one; `t20` ran everything and loses 80 of the items `t10` solves.
        # Unpaired, `t05` scores 30% against 60% and a curve through the three accuracies peaks
        # near T = 1.07. Paired, `t05` ties `t10`, and the parabola through the differences
        # (0, 0, d) at ln 0.5, 0, ln 2 peaks at T = sqrt(0.5) for every negative d.
        t10 = [index % 10 < 3 for index in range(100)] + [index % 10 < 7 for index in range(300)]
        solved = [index for index, correct in enumerate(t10) if correct]
        lost = set(solved[::3])
        self.assertEqual((sum(t10), len(lost)), (240, 80))
        job = _job(
            {"t05": 0.5, "t10": 1.0, "t20": 2.0},
            {
                "t05": t10[:100] + [None] * 300,
                "t10": t10,
                "t20": [correct and index not in lost for index, correct in enumerate(t10)],
            },
        )
        sweep = build_report([job], baseline="t10", replicates=200)["temperature"]["job"]
        self.assertEqual(sweep["best_observed"], "t10")
        self.assertIsNone(sweep["open_end"])
        self.assertEqual(sweep["probability_best"], {"t05": 0.5, "t10": 0.5, "t20": 0.0})
        optimum = sweep["fitted_optimum"]
        for key in ("temperature", "low", "high"):
            self.assertAlmostEqual(optimum[key], math.sqrt(0.5), places=6)
        self.assertEqual(sweep["plateau"], ["t05", "t10"])

    def test_arm_resolved_as_worse_leaves_the_plateau(self):
        # `t20` ran 100 items and fails five that `t10` solves: 5 pp behind, and its paired
        # interval ends below zero but above the 2 pp margin. Being resolved as worse by more
        # than the margin removes it, however close the interval's upper end comes.
        t10 = [True] * 100
        job = _job(
            {"t10": 1.0, "t20": 2.0}, {"t10": t10, "t20": [index >= 5 for index in range(100)]}
        )
        report = build_report([job], baseline="t10", replicates=1000)
        sweep = report["temperature"]["job"]
        versus = sweep["versus_best"][0]
        self.assertAlmostEqual(versus["difference"], -0.05)
        self.assertTrue(-0.02 < versus["high"] < 0.0)
        self.assertEqual(sweep["plateau"], ["t10"])

    def test_best_arm_at_an_end_of_the_sweep_gets_no_fitted_optimum(self):
        # Accuracy falls monotonically with temperature. A parabola through three such points
        # can still peak inside the sweep; the report states the open end instead.
        job = _job(
            {"t06": 0.6, "t10": 1.0, "t15": 1.5},
            {
                "t06": [index % 10 < 6 for index in range(200)],
                "t10": [index % 10 < 5 for index in range(200)],
                "t15": [index % 10 < 2 for index in range(200)],
            },
        )
        report = build_report([job], baseline="t06", replicates=200)
        sweep = report["temperature"]["job"]
        self.assertEqual((sweep["best_observed"], sweep["open_end"]), ("t06", "lowest"))
        self.assertIsNone(sweep["fitted_optimum"])
        self.assertIn("does not bracket an optimum", render_markdown(report))


class LadderPositionTest(unittest.TestCase):
    def test_position_beyond_the_levels_run_is_reported_as_a_bound(self):
        # `fails` solves two items of 200, both at the lowest level. Its fitted curve crosses
        # one half far below the ladder, at a level the trials say nothing about.
        levels = (4, 5, 6, 7)
        job = _job(
            {"solves": 1.0, "fails": 2.0},
            {
                "solves": [levels[index % 4] < 6 for index in range(200)],
                "fails": [index in (0, 4) for index in range(200)],
            },
            levels=levels,
        )
        report = build_report([job], baseline="solves", replicates=200)
        ladder = report["ladders"]["mult"]
        self.assertEqual(
            [ladder["fails"][key] for key in ("level_50", "low", "high")], [4.0, 4.0, 4.0]
        )
        self.assertTrue(5.0 < ladder["solves"]["level_50"] < 6.0)
        self.assertIn("| fails | ≤4 |", render_markdown(report))

    def test_level_solved_more_often_than_the_one_below_is_flagged(self):
        # Level 5 is solved 80% of the time and level 4 only 40%: the levels are not a ladder.
        levels = (4, 5)
        job = _job(
            {"a": 1.0, "b": 1.5},
            {
                "a": [index % 2 == 1 or index % 10 < 4 for index in range(200)],
                "b": [index % 2 == 1 and index % 10 != 9 for index in range(200)],
            },
            levels=levels,
        )
        report = build_report([job], baseline="a", replicates=200)
        (inversion,) = report["level_inversions"]
        self.assertEqual(
            (inversion["family"], inversion["lower_level"], inversion["higher_level"]),
            ("mult", 4, 5),
        )
        self.assertGreater(inversion["higher_accuracy"], inversion["lower_accuracy"])
        self.assertIn("is not a ladder at these levels", render_markdown(report))

    def test_falling_ladder_reports_no_inversion(self):
        levels = (4, 5, 6, 7)
        job = _job(
            {"a": 1.0, "b": 1.5},
            {
                "a": [levels[index % 4] < 6 for index in range(200)],
                "b": [levels[index % 4] < 5 for index in range(200)],
            },
            levels=levels,
        )
        report = build_report([job], baseline="a", replicates=200)
        self.assertEqual(report["level_inversions"], [])
        self.assertIn(
            "| a | 100.0% (50) | 100.0% (50) | 0.0% (50) | 0.0% (50) |", render_markdown(report)
        )


if __name__ == "__main__":
    unittest.main()
