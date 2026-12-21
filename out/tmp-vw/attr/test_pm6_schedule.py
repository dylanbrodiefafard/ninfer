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
import pm6_production as production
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
        term, kill = handoff.at(9, 15), handoff.at(9, 17)
        self.assertEqual(
            (handoff.TERM, handoff.HANDOFF_START, handoff.KILL, handoff.HANDOFF, handoff.LEASE_END),
            (term, handoff.at(9, 16), kill, handoff.at(9, 18), handoff.at(9, 19)),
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
                with self.assertRaisesRegex(handoff.StopRun, "GPU clearance denied"):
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

                delivered = False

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
                    nonlocal delivered
                    if (
                        reply is not None
                        and readers
                        and not delivered
                        and clock() + timeout >= arrival
                    ):
                        clock.sleep(arrival - clock())
                        delivered = True
                        return readers, [], []
                    clock.sleep(timeout)
                    return [], [], []

                self.assertEqual(
                    handoff.await_release(channel, 5, clock=clock, wait=wait), expected
                )
                self.assertEqual(clock(), arrival if expected else 5)

    def test_docker_checks_stopped_labels_without_claiming_ownership(self):
        custody = SimpleNamespace(inventory={"container_ids": []}, record=Mock())
        run = Mock(side_effect=("c" * 64, ""))
        self.assertFalse(handoff.containers_absent(custody, 10, run=run))
        self.assertTrue(handoff.containers_absent(custody, 10, run=run))
        args, deadline = run.call_args_list[0].args
        self.assertEqual(deadline, 10)
        self.assertIn("--all", args)
        self.assertIn("--no-trunc", args)
        self.assertIn(f"label={handoff.CONTAINER_LABEL}", args)
        self.assertEqual(custody.inventory["container_ids"], [])
        custody.record.assert_not_called()


class ProductionTest(unittest.TestCase):
    def inventory(self):
        uid = os.getuid()
        return {
            "window": handoff.START,
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "keeper": handoff.pid_identity(os.getpid()),
            "driver": {"pid": 410, "start_ticks": 20, "pgid": 410},
            "worker_slice": f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice",
            "units": {},
            "container_ids": [],
            "container_labels": [handoff.CONTAINER_LABEL],
            "verified": False,
        }

    def test_dry_run_reads_both_locks_and_neither_kills_nor_probes_gpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            identities = directory / "identities.json"
            paths = directory / "queue", directory / "gpu"
            for path in paths:
                path.touch()
            publish(identities, self.inventory())
            with (
                patch.object(production, "Diagnostic") as diagnostic,
                patch.object(
                    production, "inspect_locks", wraps=production.inspect_locks
                ) as inspect,
                patch.object(production, "release_holders") as release,
                patch.object(production, "verify_handoff") as verify,
                patch.object(production, "query") as query,
                patch.object(production.os, "execvp") as execute,
                production.clearance(dry_run=True, identities=identities, paths=paths),
            ):
                pass
            self.assertEqual(inspect.call_args.args[0], paths)
            self.assertIn("Nothing killed", diagnostic.return_value.write.call_args.args[0])
            for mock in (release, verify, query, execute):
                mock.assert_not_called()

    def test_only_latest_owned_ids_are_targeted_and_idle_failure_denies_exec(self):
        unit = f"ninfer-pm6-chunk-{'a' * 32}.service"
        owned = "b" * 64
        other = "c" * 64
        id_only = "d" * 64
        initial = self.inventory()
        final = {
            **initial,
            "units": {unit: {"launcher": {"pid": 411}, "pgids": []}},
            "container_ids": [owned, id_only],
        }
        for idle in (True, False):
            with self.subTest(idle=idle), tempfile.TemporaryDirectory() as tmp:
                paths = Path(tmp) / "queue", Path(tmp) / "gpu"
                for path in paths:
                    path.touch()
                clock = FakeClock(handoff.HANDOFF_START)

                def verify(
                    settled, containers, nvidia, kfd, deadline, *, log, paths=paths, clock=clock
                ):
                    for path in paths:
                        with path.open() as fd, self.assertRaises(BlockingIOError):
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    handoff.verify_handoff(
                        settled,
                        containers,
                        nvidia,
                        kfd,
                        deadline,
                        clock=clock,
                        elapsed=clock,
                        sleep=clock.sleep,
                        log=log,
                    )

                with (
                    patch.object(
                        production, "time", SimpleNamespace(time=clock, sleep=clock.sleep)
                    ),
                    patch.object(
                        production, "read_inventory", side_effect=(initial, initial, final)
                    ),
                    patch.object(production, "release_holders") as release,
                    patch.object(production, "same_pid", return_value=False),
                    patch.object(production, "finish") as finish,
                    patch.object(production, "unit_empty", return_value=True),
                    patch.object(production, "query") as query,
                    patch.object(
                        production,
                        "container_ids",
                        side_effect=lambda _deadline, label=None: (
                            {owned, other} if label and not query.called else set()
                        ),
                    ),
                    patch.object(production, "verify_handoff", side_effect=verify),
                    patch.object(production, "nvidia_idle", return_value=True),
                    patch.object(production, "kfd_idle", return_value=idle),
                ):
                    if idle:
                        with production.clearance(paths=paths) as files:
                            self.assertEqual(len(files), 2)
                        self.assertEqual(clock(), handoff.HANDOFF + 5)
                    else:
                        with (
                            self.assertRaisesRegex(handoff.StopRun, "GPU clearance denied"),
                            production.clearance(paths=paths),
                        ):
                            self.fail("uncleared GPUs allowed production")
                        self.assertEqual(clock(), handoff.PRODUCTION)
                release.assert_called_once_with(final, paths, handoff.PRODUCTION)
                self.assertEqual(finish.call_args.args[0], unit)
                query.assert_called_once_with(
                    [*handoff.DOCKER, "rm", "--force", owned], handoff.PRODUCTION
                )

    def test_removal_requires_both_id_and_label(self):
        owned, id_only, label_only = (char * 64 for char in "abc")
        with (
            patch.object(production, "container_ids", return_value={owned, label_only}) as ids,
            patch.object(production, "query") as query,
        ):
            production.remove_owned_containers({owned, id_only}, 10)
        ids.assert_called_once_with(10, label=handoff.CONTAINER_LABEL)
        query.assert_called_once_with([*handoff.DOCKER, "rm", "--force", owned], 10)

    def test_stopped_holder_escalates_but_recorded_openers_and_reused_pids_do_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue, gpu = (Path(tmp) / name for name in ("queue", "gpu"))
            queue.touch()
            gpu.touch()
            script = """
import fcntl, os, signal, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(sys.argv[1]) as fd:
    if sys.argv[2] == "lock":
        fcntl.flock(fd, fcntl.LOCK_EX)
    os.kill(os.getpid(), signal.SIGSTOP)
    while True:
        signal.pause()
"""
            with (
                gpu.open() as unrelated,
                subprocess.Popen([sys.executable, "-c", script, queue, "lock"]) as keeper,
                subprocess.Popen([sys.executable, "-c", script, queue, "open"]) as opener,
            ):
                fcntl.flock(unrelated, fcntl.LOCK_EX)
                try:
                    pid, status = os.waitpid(keeper.pid, os.WUNTRACED)
                    self.assertTrue(os.WIFSTOPPED(status))
                    _, status = os.waitpid(opener.pid, os.WUNTRACED)
                    self.assertTrue(os.WIFSTOPPED(status))
                    me = handoff.pid_identity(os.getpid())
                    record = {
                        "keeper": handoff.pid_identity(pid),
                        "driver": handoff.pid_identity(opener.pid),
                        "units": {
                            "submitter": {"launcher": {**me, "start_ticks": me["start_ticks"] + 1}}
                        },
                    }
                    with patch.object(
                        signal, "pidfd_send_signal", wraps=signal.pidfd_send_signal
                    ) as send:
                        production.release_holders(record, (queue, gpu), time.time() + 5)
                    self.assertEqual(keeper.wait(timeout=1), -signal.SIGKILL)
                    self.assertEqual(
                        [call.args[1] for call in send.call_args_list],
                        [signal.SIGCONT, signal.SIGTERM, signal.SIGKILL],
                    )
                    with queue.open() as fd:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    for child in (keeper, opener):
                        if child.poll() is None:
                            child.kill()

    def test_stalled_external_probes_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            lock = directory / "queue"
            lock.touch()
            for name in ("fuser", "docker", "nvidia-smi"):
                tool = directory / name
                tool.write_text(
                    f"#!{sys.executable}\nimport os, signal\nos.kill(os.getpid(), signal.SIGSTOP)\n"
                )
                tool.chmod(0o700)
            with patch.dict(os.environ, {"PATH": f"{tmp}:{os.environ['PATH']}"}):
                with self.assertRaisesRegex(handoff.StopRun, "inconclusive fuser"):
                    production.inspect_locks((lock,), time.time() + 0.2)
                for probe in (handoff.container_ids, handoff.nvidia_idle):
                    with self.assertRaises(subprocess.CalledProcessError):
                        probe(time.time() + 0.2)

    def test_outer_cutoff_even_with_full_stderr(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "hung.py"
            worker.write_text("import os, signal\nos.kill(os.getpid(), signal.SIGSTOP)\n")
            driver = """
import sys, time
import pm6_production as production
production.__file__ = sys.argv[1]
raise SystemExit(production.main([str(time.clock_gettime(time.CLOCK_BOOTTIME) - 239.5), '--dry-run']))
"""
            env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent)}
            cmd = [sys.executable, "-c", driver, worker]
            visible = subprocess.run(cmd, env=env, capture_output=True, timeout=3, check=False)
            self.assertNotEqual(visible.returncode, 0)
            self.assertIn(b"DO NOT START: 4-minute hard timeout expired", visible.stderr)
            reader, writer = os.pipe()
            try:
                os.set_blocking(writer, False)
                with self.assertRaises(BlockingIOError):
                    while True:
                        os.write(writer, b"x" * 4096)
                os.set_blocking(writer, True)
                blocked = subprocess.run(cmd, env=env, stderr=writer, timeout=3, check=False)
                self.assertNotEqual(blocked.returncode, 0)
                self.assertTrue(os.get_blocking(writer))
            finally:
                os.close(writer)
                os.close(reader)

    def test_clearance_transfers_locks_without_timing_out_production(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [str(Path(tmp) / name) for name in ("queue", "gpu")]
            for path in paths:
                Path(path).touch()
            worker = Path(tmp) / "checked.py"
            worker.write_text(
                "import fcntl, socket, sys\n"
                f"files = [open(path) for path in {paths!r}]\n"
                "for file in files: fcntl.flock(file, fcntl.LOCK_EX)\n"
                "with socket.socket(fileno=int(sys.argv[2])) as peer:\n"
                "    socket.send_fds(peer, [b'R'], [file.fileno() for file in files])\n"
            )
            job = """
import fcntl, sys, time
time.sleep(1.1)
for path in sys.argv[1:]:
    with open(path) as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        raise AssertionError(f'lock not held: {path}')
raise SystemExit(42)
"""
            driver = """
import sys
import pm6_production as production
production.__file__ = sys.argv[1]
raise SystemExit(production.supervise([sys.executable, '-c', *sys.argv[2:]], False, 1))
"""
            result = subprocess.run(
                [sys.executable, "-c", driver, worker, job, *paths],
                env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
                timeout=4,
                check=False,
            )
            self.assertEqual(result.returncode, 42)

    def test_busy_lock_denies_production_without_targeting_its_opener(self):
        clock = FakeClock(handoff.HANDOFF_START)
        with tempfile.TemporaryDirectory() as tmp:
            paths = Path(tmp) / "queue", Path(tmp) / "gpu"
            for path in paths:
                path.touch()
            with (
                paths[1].open() as held,
                patch.object(production, "time", SimpleNamespace(time=clock, sleep=clock.sleep)),
                patch.object(production, "read_inventory", return_value=self.inventory()),
                patch.object(production, "same_pid", return_value=False),
                patch.object(production, "verify_handoff") as verify,
                patch.object(
                    production,
                    "locks",
                    side_effect=lambda paths, deadline: handoff.locks(
                        paths, deadline, clock=clock, sleep=clock.sleep
                    ),
                ),
                patch.object(production.os, "execvp") as execute,
            ):
                fcntl.flock(held, fcntl.LOCK_EX)
                with (
                    self.assertRaisesRegex(handoff.StopRun, "timed out acquiring gpu"),
                    production.clearance(paths=paths),
                ):
                    self.fail("acquired an unrelated process's lock")
            self.assertEqual(clock(), handoff.PRODUCTION)
            verify.assert_not_called()
            execute.assert_not_called()


class NativeScopeTest(unittest.TestCase):
    @staticmethod
    def lease_paths(directory):
        paths = (directory / "queue", directory / "gpu")
        for path in paths:
            path.touch()
        return paths, directory / "identities.json"

    def assert_held(self, paths):
        for path in paths:
            with path.open() as fd, self.assertRaises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_keeper_hard_exit_needs_no_later_publication_or_driver_disconnect(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, identities = self.lease_paths(Path(tmp))
            cutoff = time.time() + 4
            with handoff.Custody(paths, cutoff - 1, cutoff, identities) as custody:
                initial = production.read_inventory(identities)
                self.assertEqual(initial["keeper"], handoff.pid_identity(initial["keeper"]["pid"]))
                self.assertEqual(initial["container_labels"], [handoff.CONTAINER_LABEL])
                self.assert_held(paths)
                identities.with_suffix(".partial").mkdir()
                with self.assertRaises(IsADirectoryError):
                    custody.record()
                self.assertEqual(production.read_inventory(identities)["container_ids"], [])
                os.kill(initial["keeper"]["pid"], signal.SIGSTOP)
                proc_stat = Path(f"/proc/{initial['keeper']['pid']}/stat")
                while time.time() < cutoff - 0.5:
                    if proc_stat.read_text().rsplit(") ", 1)[1].startswith("T "):
                        break
                    time.sleep(0.01)
                else:
                    self.fail("keeper did not stop before the cutoff")
                self.assert_held(paths)
                self.assertNotEqual(
                    custody.client.wait(timeout=max(0, cutoff - time.time()) + 1), 0
                )
                with handoff.locks(paths, time.time() + 0.2):
                    pass
                self.assertFalse(production.read_inventory(identities)["verified"])

    def test_initial_inventory_exists_before_either_lock_can_be_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, identities = self.lease_paths(Path(tmp))
            fake_now = FakeClock(handoff.START)
            fake_signal = Mock()
            channel = Mock()
            with (
                patch.object(handoff, "time", SimpleNamespace(time=fake_now)),
                patch.object(handoff, "signal", fake_signal),
                patch.object(handoff, "own_cgroup", return_value=Path("/app.slice/keeper")),
                patch.object(
                    handoff,
                    "await_release",
                    side_effect=lambda _, deadline: fake_now.sleep(deadline - fake_now()) or False,
                ),
                patch.object(handoff.sys, "stderr", new_callable=io.StringIO) as log,
            ):

                def open_locks(_paths, _deadline):
                    self.assertFalse(json.loads(identities.read_text())["verified"])
                    return handoff_locks(_paths, _deadline, clock=fake_now, sleep=fake_now.sleep)

                handoff_locks = handoff.locks
                with patch.object(handoff, "locks", side_effect=open_locks) as acquire:
                    self.assertEqual(
                        handoff.keep_locks(
                            channel,
                            paths,
                            handoff.TERM,
                            handoff.LEASE_END,
                            identities,
                            handoff.pid_identity(os.getpid()),
                        ),
                        1,
                    )
                    self.assertIn("GPU IDLENESS UNVERIFIED", log.getvalue())
                    self.assertEqual(fake_now(), handoff.LEASE_END)
                    fake_now.now = handoff.START
                    identities.unlink()
                    identities.with_suffix(".partial").mkdir()
                    with self.assertRaises(IsADirectoryError):
                        handoff.keep_locks(
                            channel,
                            paths,
                            handoff.TERM,
                            handoff.LEASE_END,
                            identities,
                            handoff.pid_identity(os.getpid()),
                        )
                    acquire.assert_called_once()
            fake_signal.setitimer.assert_any_call(fake_signal.ITIMER_REAL, 4 * 3600 + 4 * 60)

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
            paths, identities = self.lease_paths(directory)
            now = time.time()
            with (
                handoff.Custody(paths, now + 3, now + 15, identities) as custody,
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
            self.assertTrue(production.read_inventory(identities)["verified"])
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
