"""CPU-only checks for PM6 admission, absolute deadlines and native process-tree teardown."""

import fcntl
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pm6_schedule as scheduler
from pm6_plan import publish


class FakeClock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class DeadlineTest(unittest.TestCase):
    def test_absolute_deadlines_survive_startup_delay_and_leader_exit(self):
        term, kill = scheduler.at(9, 15), scheduler.at(9, 17)
        self.assertEqual(
            (scheduler.TERM, scheduler.KILL, scheduler.HANDOFF), (term, kill, scheduler.at(9, 18))
        )
        clock = FakeClock(term - 9)
        seen = []
        self.assertTrue(scheduler.admits(clock(), 8, term))
        clock.sleep(8)
        self.assertFalse(scheduler.admits(clock(), 8, term))

        def send(sig):
            seen.append((sig, clock()))

        # Exit of the leader on TERM does not clear the unit while its descendant is live.
        status = scheduler.wait_worker(
            lambda: None, send, term, kill, clock=clock, sleep=clock.sleep
        )
        self.assertEqual(status, 124)
        self.assertEqual(seen, [("TERM", term), ("KILL", kill)])

    def test_reap_after_term_does_not_wait_through_kill_deadline(self):
        clock = FakeClock(200)
        seen = []
        status = scheduler.wait_worker(
            lambda: 0 if clock() >= 203 else None,
            seen.append,
            202,
            210,
            clock=clock,
            sleep=clock.sleep,
        )
        self.assertEqual(status, 124)
        self.assertEqual(clock(), 203)
        self.assertEqual(seen, ["TERM"])

    def test_filler_resizes_to_remaining_time_and_resumes_frontier(self):
        term = scheduler.TERM
        self.assertIsNone(scheduler.choose_span("c7", 6, 90 * 60, term - 120, term))
        small = scheduler.choose_span("c7", 6, 90 * 60, term - 380, term)
        large = scheduler.choose_span("c7", 6, 90 * 60, term - 720, term)
        self.assertEqual((small.first, small.end), (6, 7))
        self.assertGreater(large.end, small.end)
        self.assertLessEqual(large.seconds, 720)
        final = scheduler.choose_span("c7", 39, 90 * 60, term - 100, term)
        self.assertEqual(final.end, 40)

    def test_estimated_order_fills_window_with_or_without_context_eight(self):
        for drop in (None, "c8"):
            now = scheduler.FIT_END
            filler_ran = False
            for name, estimate in scheduler.ORDER:
                if name == drop:
                    continue
                frontier = 0
                while span := scheduler.choose_span(
                    name, frontier, estimate * 60, now, scheduler.TERM
                ):
                    frontier = span.end
                    now += span.seconds
                    filler_ran |= name in ("c7", "c6-extra")
                    self.assertLessEqual(now, scheduler.TERM)
            self.assertTrue(filler_ran)
            self.assertLess(scheduler.TERM - now, 180)

    def test_late_resume_requires_same_fit_window_gpu_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit.json"
            weights = {"version": 1}
            self.assertEqual(scheduler.fit_receipt(path, weights), 0)
            receipt = {
                "window": scheduler.START,
                "gpu": scheduler.GPU,
                "weights": weights,
                "rows": 42,
            }
            publish(path, receipt)
            self.assertEqual(scheduler.fit_receipt(path, weights), 42)
            self.assertEqual(scheduler.fit_receipt(path, {"version": 2}), 0)
            publish(path, {**receipt, "window": scheduler.START - 86400})
            self.assertEqual(scheduler.fit_receipt(path, weights), 0)

    def test_lock_release_on_busy_second_lock_and_body_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue, gpu = (Path(tmp) / name for name in ("queue", "gpu"))
            queue.touch()
            gpu.touch()
            clock = FakeClock(1)
            with gpu.open("r+") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                with (
                    self.assertRaisesRegex(scheduler.StopRun, "gpu"),
                    scheduler.locks((queue, gpu), 2, clock=clock, sleep=clock.sleep),
                ):
                    self.fail("acquired a held lock")
            with (
                self.assertRaisesRegex(RuntimeError, "worker failed"),
                scheduler.locks((queue, gpu), 3, clock=clock, sleep=clock.sleep),
            ):
                raise RuntimeError("worker failed")
            for path in (queue, gpu):
                with path.open("r+") as fd:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


class NativeScopeTest(unittest.TestCase):
    def test_detached_term_ignoring_descendant_is_killed(self):
        # Keep this test on the same native cgroup path the launcher uses, with no real locks
        # or GPU commands. The child starts a new session and survives its parent's TERM.
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            detached = """
import os, signal, sys, time
from pathlib import Path
if os.fork() == 0:
    os.setsid()
    signal.signal(signal.SIGTERM, lambda *_: Path(sys.argv[1], 'term').touch())
    Path(sys.argv[1], 'pid').write_text(str(os.getpid()))
while True:
    time.sleep(1)
"""
            now = time.time()
            with (directory / "test.log").open("w") as log:
                status = scheduler.step(
                    "test",
                    [sys.executable, "-c", detached, tmp],
                    log,
                    estimate=0,
                    term=now + 3,
                    kill=now + 7,
                    clean_by=now + 10,
                    cpu_idle=True,
                )
            self.assertEqual(status, 124, (directory / "test.log").read_text())
            self.assertTrue((directory / "term").exists(), (directory / "test.log").read_text())
            pid = int((directory / "pid").read_text())
            try:
                stat = Path(f"/proc/{pid}/stat").read_text()
            except FileNotFoundError:
                pass
            else:
                self.assertEqual(
                    stat.rpartition(") ")[2].split()[0], "Z", "detached worker survived"
                )
            self.assertLess(time.time(), now + 10)


if __name__ == "__main__":
    os.umask(0o077)
    unittest.main()
