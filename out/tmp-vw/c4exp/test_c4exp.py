"""CPU checks for lease failure and sealed resume; no real GPU lock or device is used."""

import copy
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import receipts as R
import supervise as S


class KeeperTest(unittest.TestCase):
    def run_keeper(self, *, cutoff=0, lease=2, release=False, renew_once=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = [root / name for name in ("queue", "gpu")]
            for path in paths:
                path.touch()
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
                        str(root / "launch.json"),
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
                    self.assertEqual(read.recv(8), b"READY")
                    for path in paths:
                        with path.open("r+") as probe, self.assertRaises(BlockingIOError):
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if renew_once:
                        read.sendall(b"H")
                    if release:
                        read.sendall(b"R")
                    read.close()
                    if not release:
                        self.assertIsNone(keeper.poll(), "EOF must not release custody")
                    status = keeper.wait(timeout=4)
                    if release:
                        self.assertEqual(status, 0)
                    else:
                        self.assertIn(status, (-signal.SIGALRM, 1))
                    for path in paths:
                        with path.open("r+") as probe:
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    if keeper.poll() is None:
                        keeper.kill()

    def test_disconnect_without_until_is_bounded(self):
        self.run_keeper(lease=0.8)

    def test_heartbeat_cannot_extend_until_cutoff(self):
        self.run_keeper(cutoff=time.time() + 1.2, lease=20, renew_once=True)

    def test_verified_release(self):
        self.run_keeper(release=True)


class ResumeTest(unittest.TestCase):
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
