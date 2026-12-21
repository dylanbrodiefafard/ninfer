"""CPU-only checks for PM6 admission, absolute deadlines and native process-tree teardown."""

import fcntl
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pm6_handoff as handoff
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
                    handoff.locks((queue, gpu), 2, clock=clock, sleep=clock.sleep),
                ):
                    self.fail("acquired a held lock")
            with (
                self.assertRaisesRegex(RuntimeError, "worker failed"),
                handoff.locks((queue, gpu), 3, clock=clock, sleep=clock.sleep),
            ):
                raise RuntimeError("worker failed")
            for path in (queue, gpu):
                with path.open("r+") as fd:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


class HandoffTest(unittest.TestCase):
    def verify(self, clock, probes, deadline):
        handoff.verify_handoff(
            *probes, deadline, clock=clock, elapsed=clock, sleep=clock.sleep, log=io.StringIO()
        )

    def test_waits_for_process_groups_then_observes_five_seconds(self):
        clock = FakeClock(0)
        checks = []

        def sample(_deadline=None):
            checks.append(clock())
            return True

        self.verify(clock, (lambda _: clock() >= 3, sample, sample, sample), 9)
        self.assertEqual(checks, [t for t in range(3, 9) for _ in range(3)])

    def test_failed_sample_restarts_idle_window(self):
        for stage in range(4):
            with self.subTest(stage=stage):
                clock = FakeClock(0)
                probes = [Mock(return_value=True) for _ in range(4)]
                probes[stage] = lambda *_, clock=clock: clock() != 2
                self.verify(clock, probes, 10)
                self.assertEqual(clock(), 8)

    def test_kill_dispatch_is_not_cleanup_confirmation(self):
        clock = FakeClock(0)
        client = Mock()
        client.poll.return_value = 124
        with (
            patch.object(scheduler, "time", SimpleNamespace(time=clock, sleep=clock.sleep)),
            patch.object(scheduler, "control", return_value=None) as control,
            self.assertRaisesRegex(handoff.StopRun, "cannot confirm cleanup"),
        ):
            scheduler.finish("pm6.service", Path("/sys/fs/cgroup/pm6.service"), client, 1, None)
        client.wait.assert_called_once()
        self.assertTrue(any(args.args[1][0] == "kill" for args in control.call_args_list))
        self.assertAlmostEqual(clock(), 1)

    def test_unconfirmed_probe_denies_handoff_at_deadline(self):
        cases = (
            (0, False),  # A process group has not exited.
            (0, scheduler.StopRun("systemd control unavailable")),
            (1, False),  # The container label or an owned ID is still present.
            (1, subprocess.TimeoutExpired("docker", 2)),
            (2, False),  # NVIDIA still reports a compute PID.
            (2, subprocess.CalledProcessError(1, "nvidia-smi")),
            (3, False),  # KFD still reports a compute PID.
            (3, FileNotFoundError("missing KFD inventory")),
        )
        for stage, outcome in cases:
            with self.subTest(stage=stage, outcome=outcome):
                clock = FakeClock(0)
                probes = [Mock(return_value=True) for _ in range(4)]
                if isinstance(outcome, Exception):
                    probes[stage].side_effect = outcome
                else:
                    probes[stage].return_value = outcome
                with self.assertRaisesRegex(handoff.StopRun, "both locks retained"):
                    self.verify(clock, probes, 7)
                self.assertEqual(clock(), 7)

    def test_clean_probe_completing_at_deadline_cannot_release(self):
        clock = FakeClock(0)
        with self.assertRaises(handoff.StopRun):
            self.verify(clock, [Mock(return_value=True) for _ in range(4)], 5)

    def test_keeper_only_accepts_explicit_release_before_deadline(self):
        for reply, arrival, expected in (
            (b"R", 4, True),
            (b"R", 5, False),
            (b"", 2, False),
            (b"X", 3, False),
            (None, 5, False),
        ):
            with self.subTest(reply=reply, arrival=arrival):
                clock = FakeClock(0)
                channel = Mock()
                channel.recv.return_value = reply

                def wait(
                    readers,
                    _writers,
                    _exceptional,
                    timeout,
                    *,
                    clock=clock,
                    arrival=arrival,
                    reply=reply,
                ):
                    self.assertEqual(timeout, 5)
                    clock.sleep(arrival)
                    return (readers if reply is not None else [], [], [])

                self.assertEqual(
                    handoff.await_release(channel, 5, clock=clock, wait=wait), expected
                )

    def test_docker_checks_stopped_labels_and_remembers_full_ids(self):
        container = "c" * 64
        custody = SimpleNamespace(container_ids=set(), record=Mock())
        responses = iter((container, container, "", container, "", ""))

        def run(args, deadline):
            self.assertIn("--all", args)
            self.assertIn("--no-trunc", args)
            self.assertEqual(deadline, 10)
            return next(responses)

        run = Mock(side_effect=run)
        self.assertFalse(handoff.containers_absent(custody, 10, run=run))
        self.assertFalse(handoff.containers_absent(custody, 10, run=run))
        self.assertTrue(handoff.containers_absent(custody, 10, run=run))
        self.assertIn(handoff.CONTAINER_LABEL, run.call_args_list[0].args[0])
        self.assertNotIn("--filter", run.call_args_list[3].args[0])
        self.assertEqual(custody.container_ids, {container})
        custody.record.assert_called_once()


class NativeScopeTest(unittest.TestCase):
    @staticmethod
    def lease_paths(directory):
        paths = (directory / "queue", directory / "gpu")
        for path in paths:
            path.touch()
        return paths, directory / "active", directory / "holding"

    def assert_held(self, paths):
        for path in paths:
            with path.open() as fd, self.assertRaises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_failed_driver_leaves_both_flocks_and_an_exact_identity_marker(self):
        # Deliberately bypass driver unwinding. The independent service must observe EOF,
        # retain the advisory locks and publish the last inventory without the driver.
        with tempfile.TemporaryDirectory() as tmp:
            paths, active, marker = self.lease_paths(Path(tmp))
            driver = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """
import os, sys, time
from pathlib import Path
from pm6_handoff import Custody
active, marker, *paths = map(Path, sys.argv[1:])
with Custody(paths, time.time() + 8, time.time() + 10, active, marker) as custody:
    custody.units['ninfer-pm6-test.service'] = None
    custody.container_ids.add('c' * 64)
    custody.record()
    os._exit(7)
""",
                    str(active),
                    str(marker),
                    *map(str, paths),
                ],
                cwd=Path(handoff.__file__).parent,
                timeout=12,
                check=False,
            )
            keeper = json.loads(active.read_text())["keeper"]
            try:
                self.assertEqual(driver.returncode, 7)
                deadline = time.monotonic() + 3
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                record = json.loads(marker.read_text())
                self.assertEqual(record["keeper"], keeper)
                self.assertEqual(set(record["units"]), {"ninfer-pm6-test.service"})
                self.assertEqual(record["container_ids"], ["c" * 64])
                self.assertIn("HOLDING BOTH GPU LOCKS", record["error"])
                self.assert_held(paths)
                self.assertEqual(handoff.pid_identity(keeper["pid"]), keeper)
                os.kill(keeper["pid"], signal.SIGTERM)
                self.assert_held(paths)
            finally:
                if handoff.pid_identity(keeper["pid"]) == keeper:
                    os.kill(keeper["pid"], signal.SIGKILL)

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
            paths, active, marker = self.lease_paths(directory)
            now = time.time()
            with (
                handoff.Custody(paths, now + 3, now + 15, active, marker) as custody,
                (directory / "test.log").open("w") as log,
            ):
                keeper = custody.inventory["keeper"]
                try:
                    groups = scheduler.ProcessGroups(custody)
                    status = scheduler.step(
                        groups,
                        "test",
                        [sys.executable, "-c", detached, tmp],
                        log,
                        estimate=0,
                        term=now + 3,
                        kill=now + 7,
                        clean_by=now + 10,
                        cpu_idle=True,
                    )
                    self.assertTrue(groups.settled(now + 10, log))
                    self.assert_held(paths)
                    clock = FakeClock(0)
                    handoff.verify_handoff(
                        lambda _: groups.settled(now + 10, log),
                        lambda _: True,
                        lambda _: True,
                        lambda: True,
                        6,
                        clock=clock,
                        elapsed=clock,
                        sleep=clock.sleep,
                    )
                    custody.release(now + 15)
                finally:
                    if custody.client.poll() is None:
                        if handoff.pid_identity(keeper["pid"]) == keeper:
                            os.kill(keeper["pid"], signal.SIGKILL)
                        custody.client.wait(timeout=3)
            self.assertFalse(marker.exists())
            for path in paths:
                with path.open() as fd:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
