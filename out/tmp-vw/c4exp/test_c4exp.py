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
from contextlib import contextmanager
from importlib.machinery import PathFinder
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
            for path in paths:
                path.touch()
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

    def test_verified_release(self):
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
    def exercise_transfer(self, *, missing):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = tuple(root / name for name in ("queue", "gpu"))
            for path in paths:
                path.touch()
            path = root / "c4exp/launch.json"
            if not missing:
                path.parent.mkdir()
                departed = {"pid": 2**30, "start_ticks": 1, "pgid": 1}
                R.publish(
                    path,
                    dict(
                        boot_id=S.BOOT.read_text().strip(),
                        unit="ninfer-c4exp-" + "0" * 32 + ".service",
                        driver=departed,
                        keeper=departed,
                        launcher=None,
                    ),
                )
            receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with (
                receiver,
                sender,
                patch.object(S, "LOCKS", paths),
                patch.object(S, "workers_empty", return_value=True) as scopes,
                patch.object(S, "unit_empty", return_value=True),
                patch.object(S, "gpu_idle", return_value=True) as gpu,
                patch.object(
                    S, "publish", side_effect=OSError(28, "No space left on device")
                ) as write,
                patch.object(S.time, "monotonic", side_effect=[0, 5, 6, 11]),
                patch.object(S.time, "sleep"),
            ):
                S.clear_for_production(path, sender, time.time() + 4)
                scopes.assert_called()
                gpu.assert_called()
                write.assert_not_called()
                receiver.settimeout(1)
                with S.receive_locks(receiver, b"R"):
                    for lock in paths:
                        with lock.open("r+") as probe, self.assertRaises(BlockingIOError):
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_missing_scratch_directory_does_not_block_transfer(self):
        self.exercise_transfer(missing=True)

    def test_unwritable_record_does_not_block_transfer(self):
        self.exercise_transfer(missing=False)

    def test_missing_record_does_not_bypass_active_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = tuple(root / name for name in ("queue", "gpu"))
            for path in paths:
                path.touch()
            unit = "ninfer-c4exp-" + "0" * 32 + ".service"
            listed = subprocess.CompletedProcess([], 0, stdout=f"{unit} loaded active running\n")
            receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with (
                receiver,
                sender,
                patch.object(S, "LOCKS", paths),
                patch.object(S, "query", return_value=listed),
                patch.object(S, "unit_empty", return_value=False) as scope,
                patch.object(S, "gpu_idle", return_value=True),
                self.assertRaisesRegex(S.StopRun, "clearance unverified"),
            ):
                S.clear_for_production(root / "c4exp/launch.json", sender, time.time() + 0.1)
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
