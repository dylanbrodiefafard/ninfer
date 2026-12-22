#!/usr/bin/env python3
"""Device-free tests of mxb3_hip_qual.py: the speed table, the start guards and the resume rules."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mxb3_hip_qual as qual


def bench_log(base: tuple[float, float], candidate: tuple[float, float]) -> str:
    """The bench's output for one ABBA of one width."""
    lines = ["AMD Radeon AI PRO R9700 (gfx1201)"]
    legs = (
        ("IQ2_XS", base[0]),
        ("MXB3", candidate[0]),
        ("MXB3", candidate[1]),
        ("IQ2_XS", base[1]),
    )
    for name, us in legs:
        lines.append(f"\n{name}/{name}: record 10229760 bytes, mode uniform")
        lines.append(
            f"  T=1     call   {us + 9:.2f} us  50.0%  chained   {us:.2f} us  60.0%"
            f"  100.0 TOPS  (61.4 MB of records)"
        )
    return "\n".join(lines)


class SpeedTable(unittest.TestCase):
    def test_ratio_uses_both_legs(self) -> None:
        table = qual.speed_table([bench_log((100.0, 110.0), (140.0, 154.0))])
        self.assertIn("105.00     147.00  1.400", table)
        self.assertIn(": none", table)

    def test_slower_than_the_bytes_is_named(self) -> None:
        table = qual.speed_table([bench_log((100.0, 100.0), (160.0, 160.0))])
        self.assertIn("uniform T=1 (1.600)", table)

    def test_a_missing_leg_is_an_error(self) -> None:
        log = bench_log((100.0, 100.0), (140.0, 140.0)).rsplit("\nIQ2_XS", 1)[0]
        with self.assertRaises(ValueError):
            qual.speed_table([log])


class Runner(unittest.TestCase):
    """main() with the containers, the card and the lock replaced."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "lock").touch()
        self.ran: list[str] = []
        self.failing: set[str] = set()
        self.digests = {qual.TEST: "test-1", qual.BENCH: "bench-1"}
        self.seconds = 10.0
        for name, value in {
            "GPU_LOCK": self.root / "lock",
            "render_node": lambda _card: Path("/dev/null"),
            "binary_digests": lambda: self.digests,
            "blocker": lambda _card: None,
            "run_step": self.run_step,
        }.items():
            patch = mock.patch.object(qual, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def run_step(self, step, _node, log, _limit):
        self.ran.append(step.name)
        log.write_text(bench_log((100.0, 100.0), (140.0, 140.0)) if step.is_speed else "")
        return (1 if step.name in self.failing else 0), self.seconds

    def run_main(self) -> int:
        with mock.patch.object(sys, "argv", ["qual", "--results", str(self.root / "results")]):
            return qual.main()

    def test_a_failed_step_is_repeated_and_passed_ones_are_not(self) -> None:
        self.failing = {"mixed"}
        self.assertEqual(self.run_main(), 1)
        self.assertEqual(self.ran, ["lanes", "mixed"])
        self.failing = set()
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.ran[2:], [s.name for s in qual.STEPS[1:]])

    def test_a_new_binary_repeats_its_steps(self) -> None:
        self.assertEqual(self.run_main(), 0)
        self.ran.clear()
        self.digests[qual.BENCH] = "bench-2"
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.ran, [s.name for s in qual.STEPS if s.is_speed])

    def test_the_budget_covers_every_run(self) -> None:
        self.seconds = qual.GPU_BUDGET_SECONDS / 2
        self.assertEqual(self.run_main(), 1)
        self.assertEqual(self.ran, ["lanes", "mixed"])

    def test_a_blocked_start_uses_no_gpu(self) -> None:
        with mock.patch.object(qual, "blocker", lambda _card: "busy"):
            self.assertEqual(self.run_main(), qual.UNFINISHED)
        self.assertEqual(self.ran, [])
        self.assertFalse((self.root / "results/state.json").exists())

    def test_an_interrupt_is_charged(self) -> None:
        def interrupted(*_args):
            raise KeyboardInterrupt

        with mock.patch.object(qual, "run_step", interrupted), self.assertRaises(KeyboardInterrupt):
            self.run_main()
        state = json.loads((self.root / "results/state.json").read_text())
        self.assertEqual(state["passed"], {})
        self.assertGreater(state["gpu_seconds"], 0.0)


class Guards(unittest.TestCase):
    def test_the_integrated_gpu_is_refused(self) -> None:
        self.assertNotIn("0000:7f:00.0", qual.CARDS)
        with self.assertRaises(RuntimeError):
            qual.render_node("0000:7f:00.0")

    def test_limits_fit_the_budget(self) -> None:
        self.assertLessEqual(sum(s.limit_seconds for s in qual.STEPS), qual.GPU_BUDGET_SECONDS)


if __name__ == "__main__":
    unittest.main()
