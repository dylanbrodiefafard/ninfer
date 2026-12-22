"""CPU checks for lease failure and sealed resume; no real GPU lock or device is used."""

import copy
import fcntl
import importlib
import json
import os
import py_compile
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from contextlib import contextmanager
from importlib.machinery import PathFinder
from importlib.metadata import entry_points
from pathlib import Path
from unittest.mock import patch

import receipts as R
import supervise as S
from pinned import Sources


class KeeperTest(unittest.TestCase):
    @contextmanager
    def keeper(self, cutoff, lease):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = [root / name for name in ("queue", "gpu")]
            paths[1].touch()
            scratch = root / "c4exp"
            scratch.mkdir()
            read, write = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            code = """
import json, socket, sys
from pathlib import Path
from supervise import keep
fd, cutoff, identity, driver, lease, *paths = sys.argv[1:]
with socket.socket(fileno=int(fd)) as channel:
    sys.exit(keep(channel, float(cutoff), Path(identity), 'ninfer-c4exp-' + '0'*32 + '.service',
                  json.loads(driver), watchdog=lambda: None, paths=tuple(map(Path, paths)),
                  lease=float(lease)))
"""
            with (
                read,
                write,
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        code,
                        str(write.fileno()),
                        str(cutoff),
                        str(scratch / "launch.json"),
                        json.dumps(S.pid_identity(os.getpid())),
                        str(lease),
                        *map(str, paths),
                    ],
                    pass_fds=(write.fileno(),),
                    cwd=S.HERE,
                ) as keeper,
            ):
                try:
                    write.close()
                    read.settimeout(4)
                    yield read, keeper, paths
                finally:
                    if keeper.poll() is None:
                        keeper.kill()

    def assert_locked(self, paths):
        for path in paths:
            with path.open("r+") as probe, self.assertRaises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def assert_unlocked(self, paths):
        for path in paths:
            with path.open("r+") as probe:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def run_keeper(self, *, cutoff=0, lease=2, release=False, renew_once=False):
        with self.keeper(cutoff, lease) as (channel, keeper, paths):
            with S.receive_locks(channel, b"READY"):
                self.assert_locked(paths)
            if renew_once:
                channel.sendall(b"H")
            if release:
                channel.sendall(b"R")
            channel.close()
            if not release:
                self.assertIsNone(keeper.poll(), "EOF must not release custody")
            status = keeper.wait(timeout=4)
            if release:
                self.assertEqual(status, 0)
            else:
                self.assertIn(status, (-signal.SIGALRM, 1))
            self.assert_unlocked(paths)

    def test_disconnect_without_until_is_bounded(self):
        self.run_keeper(lease=0.8)

    def test_heartbeat_cannot_extend_until_cutoff(self):
        self.run_keeper(cutoff=time.time() + 1.2, lease=20, renew_once=True)

    def test_keeper_creates_missing_queue_lock(self):
        self.run_keeper(release=True)

    def test_worker_keeps_both_locks_after_keeper_is_killed(self):
        with self.keeper(0, 20) as (channel, keeper, paths):
            worker = S.start_worker(
                channel, time.time() + 4, [sys.executable, "-c", "import time; time.sleep(30)"]
            )
            with worker:
                try:
                    keeper.kill()
                    self.assertEqual(keeper.wait(timeout=4), -signal.SIGKILL)
                    self.assertIsNone(worker.poll())
                    self.assert_locked(paths)
                finally:
                    worker.kill()
                    worker.wait(timeout=4)
            self.assert_unlocked(paths)


class HandoffTest(unittest.TestCase):
    UNIT = "ninfer-c4exp-" + "0" * 32 + ".service"

    def exercise_transfer(self, *, missing=False, stale=False, cold_boot=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = tuple(root / name for name in ("queue", "gpu"))
            for lock in paths[1:] if cold_boot else paths:
                lock.touch()
            gpu_inode = paths[1].stat().st_ino
            path = root / "c4exp/launch.json"
            boot_id = S.BOOT.read_text().strip()
            if not missing:
                path.parent.mkdir()
                identity = (
                    S.pid_identity(os.getpid())
                    if stale
                    else {"pid": 2**30, "start_ticks": 1, "pgid": 1}
                )
                record = dict(
                    boot_id=str(uuid.uuid4()) if stale else boot_id,
                    unit=self.UNIT,
                    driver=identity,
                    keeper=identity,
                    launcher=identity if stale else None,
                )
                R.publish(path, record)
            receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with (
                receiver,
                sender,
                patch.object(S, "LOCKS", paths),
                patch.object(S, "workers_empty", return_value=True) as scopes,
                patch.object(S, "unit_empty", return_value=True) as identified_scope,
                patch.object(S, "signal_pid", wraps=None if stale else S.signal_pid) as send_signal,
                patch.object(S, "gpu_idle", return_value=True) as gpu,
                patch.object(
                    S, "publish", side_effect=OSError(28, "No space left on device")
                ) as write,
                patch.object(S.time, "monotonic", side_effect=[0, 5]),
                patch.object(S.time, "sleep"),
            ):
                S.clear_for_production(path, sender, time.time() + 4)
                scopes.assert_called()
                gpu.assert_called()
                write.assert_not_called()
                if stale:
                    send_signal.assert_not_called()
                    identified_scope.assert_not_called()
                receiver.settimeout(1)
                with S.receive_locks(receiver, b"R"):
                    for lock in paths:
                        with lock.open("r+") as probe, self.assertRaises(BlockingIOError):
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

            self.assertEqual(paths[1].stat().st_ino, gpu_inode)
            if stale:
                current = dict(record, boot_id=boot_id)
                S.publish_launch(path, current)
                self.assertEqual(S.inventory(path), current)

    def test_previous_boot_cannot_signal_current_pids_or_block_relaunch(self):
        self.exercise_transfer(stale=True, cold_boot=True)

    def record_departed_worker(self, root):
        path = root / "c4exp/launch.json"
        path.parent.mkdir()
        departed = {"pid": 2**30, "start_ticks": 1, "pgid": 1}
        R.publish(
            path,
            dict(
                boot_id=S.BOOT.read_text().strip(),
                unit=self.UNIT,
                driver=departed,
                keeper=departed,
                launcher=None,
            ),
        )
        return path

    def test_scope_query_failures_retry_before_and_after_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = tuple(root / name for name in ("queue", "gpu"))
            path = self.record_departed_worker(root)
            calls = root / "calls"
            systemctl = root / "systemctl"
            systemctl.write_text(
                f"#!{sys.executable}\n"
                "import sys, time\n"
                "from pathlib import Path\n"
                f"calls = Path({str(calls)!r})\n"
                "action = sys.argv[2]\n"
                "with calls.open('a') as log: print(action, file=log)\n"
                "if action == 'show':\n"
                "    count = calls.read_text().splitlines().count('show')\n"
                "    if count == 1: time.sleep(30)\n"
                "    if count == 3: sys.exit(1)\n"
                "    state = 'active' if count == 2 else 'inactive'\n"
                "    print(f'ActiveState={state}\\nControlGroup=\\nJob=')\n"
            )
            systemctl.chmod(0o700)
            receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with (
                receiver,
                sender,
                patch.dict(os.environ, {"PATH": f"{root}:{os.environ['PATH']}"}),
                patch.object(S, "LOCKS", paths),
                patch.object(
                    S, "lock_users_clear", side_effect=AssertionError("unexpected fallback")
                ),
                patch.object(S, "gpu_idle", return_value=True) as gpu,
                patch.object(S.time, "monotonic", side_effect=[0, 5]),
                patch.object(S.time, "sleep"),
            ):
                S.clear_for_production(path, sender, time.time() + 4)
                receiver.settimeout(1)
                with S.receive_locks(receiver, b"R"):
                    gpu.assert_called()
                self.assertEqual(
                    calls.read_text().splitlines(),
                    ["show", "show", "stop", "show", "show", "list-units", "list-units"],
                )

    def test_manager_unavailable_falls_back_to_real_lock_users(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = tuple(root / name for name in ("queue", "gpu"))
            path = self.record_departed_worker(root)
            paths[1].touch()
            systemctl = root / "systemctl"
            systemctl.write_text("#!/bin/sh\nexit 1\n")
            systemctl.chmod(0o700)
            receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with (
                receiver,
                sender,
                patch.dict(os.environ, {"PATH": f"{root}:{os.environ['PATH']}"}),
                patch.object(S, "LOCKS", paths),
                patch.object(S, "gpu_idle", return_value=True) as gpu,
                patch.object(S.time, "monotonic", side_effect=[0, 5]),
                patch.object(S.time, "sleep"),
                subprocess.Popen(
                    ["sh", "-c", 'exec 9<"$1"; echo ready; read -r _', "sh", paths[1]],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                ) as other_user,
            ):
                try:
                    self.assertEqual(other_user.stdout.readline(), b"ready\n")
                    with self.assertRaisesRegex(S.StopRun, "clearance unverified"):
                        S.clear_for_production(path, sender, time.time() + 1)
                    gpu.assert_not_called()
                finally:
                    other_user.stdin.close()
                    other_user.wait(timeout=1)
                S.clear_for_production(path, sender, time.time() + 4)
                receiver.settimeout(1)
                with S.receive_locks(receiver, b"R"):
                    for lock in paths:
                        with lock.open("r+") as probe, self.assertRaises(BlockingIOError):
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(gpu.call_count, 2)

    def test_stuck_submitter_is_killed_before_worker_and_gpu_clearance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = tuple(root / name for name in ("queue", "gpu"))
            for lock in paths:
                lock.touch()
            path = root / "c4exp/launch.json"
            path.parent.mkdir()
            departed = {"pid": 2**30, "start_ticks": 1, "pgid": 1}
            receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with (
                receiver,
                sender,
                subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
                ) as client,
            ):
                try:
                    R.publish(
                        path,
                        dict(
                            boot_id=S.BOOT.read_text().strip(),
                            unit=self.UNIT,
                            driver=departed,
                            keeper=departed,
                            launcher=S.pid_identity(client.pid),
                        ),
                    )

                    def empty(unit, _deadline):
                        self.assertEqual(unit, self.UNIT)
                        self.assertEqual(client.wait(timeout=0.5), -signal.SIGKILL)
                        return True

                    with (
                        patch.object(S, "LOCKS", paths),
                        patch.object(S, "unit_empty", side_effect=empty) as scope,
                        patch.object(S, "workers_empty", return_value=True),
                        patch.object(S, "gpu_idle", return_value=True) as gpu,
                        patch.object(S.time, "monotonic", side_effect=[0, 5]),
                        patch.object(S.time, "sleep"),
                    ):
                        S.clear_for_production(path, sender, time.time() + 4)
                        scope.assert_called()
                        gpu.assert_called()
                        receiver.settimeout(1)
                        with S.receive_locks(receiver, b"R"):
                            for lock in paths:
                                with lock.open("r+") as probe, self.assertRaises(BlockingIOError):
                                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    if client.poll() is None:
                        client.kill()

    def test_worker_submitter_registers_the_pid_that_execs_systemd_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "c4exp/launch.json"
            path.parent.mkdir()
            owner = S.pid_identity(os.getpid())
            R.publish(
                path,
                dict(
                    boot_id=S.BOOT.read_text().strip(),
                    unit=self.UNIT,
                    driver=owner,
                    keeper=owner,
                    launcher=None,
                ),
            )
            submit = root / "systemd-run"
            submit.write_text(
                f"#!{sys.executable}\n"
                "import json, os\n"
                f"with open({str(path)!r}) as f: record = json.load(f)\n"
                "assert record['launcher']['pid'] == os.getpid()\n"
            )
            submit.chmod(0o700)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")
            for key in S.ENV:
                env.setdefault(key, "")
            subprocess.run(
                [
                    sys.executable,
                    S.__file__,
                    "submit",
                    path,
                    self.UNIT,
                    str(time.time() + 4),
                    "0",
                    sys.executable,
                    "codec",
                ],
                env=env,
                check=True,
                timeout=4,
            )

    def test_handoff_deadline_does_not_exec_production_with_publication_blocked(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "c4exp/launch.json"
            deadline = time.time() + 0.3
            with (
                S.publication_lock(path, deadline),
                patch.object(S.os, "execvp") as execute,
                self.assertRaisesRegex(S.StopRun, "did not clear"),
            ):
                S.production(path, ["production"], deadline)
            execute.assert_not_called()

    def test_external_probe_ignoring_term_is_killed_at_its_deadline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            probe = root / "systemctl"
            ready = root / "ready"
            probe.write_text(
                f"#!{sys.executable}\n"
                "import os, signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                f"with open({str(ready)!r}, 'w') as f: f.write(str(os.getpid()))\n"
                "time.sleep(30)\n"
            )
            probe.chmod(0o700)
            with (
                patch.dict(os.environ, {"PATH": f"{root}:{os.environ['PATH']}"}),
                self.assertRaises(subprocess.CalledProcessError) as error,
            ):
                S.systemctl(self.UNIT, ["show"], time.time() + 0.5)
            self.assertEqual(error.exception.returncode, -signal.SIGKILL)
            try:
                fields = Path(f"/proc/{int(ready.read_text())}/stat").read_text()
            except FileNotFoundError:
                pass  # Already reaped.
            else:
                self.assertIn(fields.rsplit(") ", 1)[1].split()[0], ("Z", "X"))

    def test_missing_scratch_directory_does_not_block_transfer(self):
        self.exercise_transfer(missing=True)

    def test_unwritable_record_does_not_block_transfer(self):
        self.exercise_transfer(missing=False)

    def test_corrupt_record_stops_only_owned_lock_users_and_still_checks_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = tuple(root / name for name in ("queue", "gpu"))
            path = root / "c4exp/launch.json"
            path.parent.mkdir()
            path.write_text("{")
            launcher, foreign = (root / name for name in ("launch.sh", "foreign.sh"))
            launcher.write_text('set -e\nexec 9>"$1"\nflock -n 9\necho ready\nread -r _\n')
            foreign.write_text('set -e\nexec 9>"$1"\necho ready\nread -r _\n')
            receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with (
                receiver,
                sender,
                patch.object(S, "HERE", root),
                patch.object(S, "LOCKS", paths),
                patch.object(S, "workers_empty", return_value=True),
                patch.object(S, "gpu_idle", return_value=True) as gpu,
                subprocess.Popen(
                    ["bash", launcher, paths[0]], stdin=subprocess.PIPE, stdout=subprocess.PIPE
                ) as c4,
                subprocess.Popen(
                    ["bash", foreign, paths[1], launcher],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                ) as other,
            ):
                try:
                    for child in (c4, other):
                        self.assertEqual(child.stdout.readline(), b"ready\n")
                    with self.assertRaisesRegex(S.StopRun, "clearance unverified"):
                        S.clear_for_production(path, sender, time.time() + 0.5)
                    self.assertEqual(c4.wait(timeout=1), -signal.SIGKILL)
                    self.assertIsNone(other.poll())
                    gpu.assert_not_called()
                finally:
                    for child in (c4, other):
                        child.stdin.close()
                        child.wait(timeout=1)
                # Valid JSON with a bad schema is also unusable, even after the lock users exit.
                path.write_text(json.dumps(dict(boot_id=S.BOOT.read_text().strip(), unit=None)))
                with (
                    patch.object(S.time, "monotonic", side_effect=[0, 5]),
                    patch.object(S.time, "sleep"),
                ):
                    S.clear_for_production(path, sender, time.time() + 4)
                self.assertEqual(gpu.call_count, 2)
                receiver.settimeout(1)
                with S.receive_locks(receiver, b"R"):
                    for lock in paths:
                        with lock.open("r+") as fd, self.assertRaises(BlockingIOError):
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_missing_record_does_not_bypass_active_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = tuple(root / name for name in ("queue", "gpu"))
            for path in paths:
                path.touch()
            unit = "ninfer-c4exp-" + "0" * 32 + ".service"
            listed = subprocess.CompletedProcess([], 0, stdout=f"{unit} loaded active running\n")
            real_query = S.query

            def query(args, deadline):
                return listed if args[0] == "systemctl" else real_query(args, deadline)

            receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with (
                receiver,
                sender,
                patch.object(S, "LOCKS", paths),
                patch.object(S, "query", side_effect=query),
                patch.object(S, "unit_empty", return_value=False) as scope,
                patch.object(S, "gpu_idle", return_value=True),
                self.assertRaisesRegex(S.StopRun, "clearance unverified"),
            ):
                S.clear_for_production(root / "c4exp/launch.json", sender, time.time() + 0.3)
            scope.assert_called()


class ResumeTest(unittest.TestCase):
    def test_receipt_hashes_executed_source_not_bytecode_or_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            name = "_c4_test_replay_dependency"
            path = root / f"{name}.py"
            stale, current, replacement = b"VALUE = 1\n", b"VALUE = 2\n", b"VALUE = 3\n"
            path.write_bytes(stale)
            mtime = path.stat().st_mtime_ns
            py_compile.compile(str(path), doraise=True)
            path.write_bytes(current)
            os.utime(path, ns=(mtime, mtime))
            sources = Sources((root,))
            with (
                patch.object(sys, "path", [str(root), *sys.path]),
                patch.object(
                    sys, "meta_path", [sources if f is PathFinder else f for f in sys.meta_path]
                ),
            ):
                try:
                    mod = importlib.import_module(name)
                    path.write_bytes(replacement)
                    self.assertEqual(mod.VALUE, 2)
                    self.assertEqual(sources.digests(), {str(path): R.sha(current)})
                finally:
                    sys.modules.pop(name, None)

    def test_pinned_imports_keep_installed_entry_points_visible(self):
        # Triton discovers its GPU backends through importlib.metadata entry points.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            info = root / "c4_test_backend-1.0.dist-info"
            info.mkdir()
            info.joinpath("METADATA").write_text("Name: c4-test-backend\nVersion: 1.0\n")
            info.joinpath("entry_points.txt").write_text("[c4.test]\nbackend = c4_test_backend\n")
            sources = Sources((root,))
            with (
                patch.object(sys, "path", [str(root), *sys.path]),
                patch.object(
                    sys, "meta_path", [sources if f is PathFinder else f for f in sys.meta_path]
                ),
            ):
                names = [entry.name for entry in entry_points(group="c4.test")]
            self.assertEqual(names, ["backend"])

    def test_changed_input_does_not_reuse_raw_or_report(self):
        receipt = {
            "run": {"panel": {"rows": [{"name": "a", "probes": [1, 3]}], "sha256": "panel"}},
            "arms": [["test-arm", "38:215:xs_down"]],
            "unit": "codec",
            "iq_donor": {"sha256": "donor"},
        }
        arms = ["null", "test-arm", "full", "noise"]
        raw = dict(
            receipt=receipt,
            arms=arms,
            values={"a": {arm: {"terms": [[1, 2, 3], [4, 5, 6]]} for arm in [*arms, "base"]}},
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / R.sha(R.encode(receipt))
            directory.mkdir()
            R.publish(directory / "addback.json", raw)
            digest, _, complete = R.load_result(directory, receipt)
            self.assertFalse(complete)
            R.publish(
                directory / "report.json",
                dict(receipt=receipt, raw_sha256=digest, metrics={"rows/tc": {}, "rows/eos": {}}),
            )
            self.assertTrue(R.load_result(directory, receipt)[2])
            changed = copy.deepcopy(receipt)
            changed["run"]["panel"]["rows"][0]["probes"].reverse()
            changed_dir = root / R.sha(R.encode(changed))
            self.assertEqual(R.load_result(changed_dir, changed), (None, None, False))
            with self.assertRaisesRegex(ValueError, "raw result receipt mismatch"):
                R.load_result(directory, changed)
            raw["values"]["a"]["base"]["terms"][0][0] = 0
            R.publish(directory / "addback.json", raw)
            with self.assertRaisesRegex(ValueError, "report receipt mismatch"):
                R.load_result(directory, receipt)

    def test_file_hash_and_payload_use_the_open_descriptor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            donor = root / "donor"
            donor.write_bytes(b"first")
            with donor.open("rb") as stream:
                replacement = root / "replacement"
                replacement.write_bytes(b"other")
                replacement.replace(donor)
                self.assertEqual(R.snapshot(stream)[0], R.sha(b"first"))
                self.assertEqual(R.fd_path(stream).read_bytes(), b"first")
                self.assertNotEqual(R.snapshot(stream)[0], R.read(donor, parse=False)[0])


if __name__ == "__main__":
    unittest.main()
