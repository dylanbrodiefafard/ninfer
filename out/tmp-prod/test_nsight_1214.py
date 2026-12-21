"""CPU checks for the production profile's guard, deadline, and resume boundary."""

import contextlib
import fcntl
import io
import json
import signal
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import nsight_1214 as launch


class LauncherTest(unittest.TestCase):
    def test_dry_run_refuses_production_or_prints_read_only_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "models/deepseek-1214-packs/profile-pack/step2/superset.ninfer"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"pack")
            engram = root / "engram"
            engram.write_bytes(b"engram")
            libs = root / "libs"
            libs.mkdir()
            for library in ("libdw.so.1", "libelf.so.1"):
                (libs / library).write_bytes(b"library")
            record = {
                "status": "PASS",
                "artifact": {"sha256": "a" * 64},
                "executable": {
                    "server_sha256": "b" * 64,
                    "image_id": "sha256:" + "c" * 64,
                    "build_dir": launch.BUILD,
                },
            }
            stage = (
                root
                / f"out/worktrees/{launch.BUILD_SUBPATH}/out/tmp-vw/runs/max-profile-pack/step3"
            )
            stage.mkdir(parents=True)
            (stage / "verdict.record").write_text(json.dumps(record))
            (stage / "verdict").hardlink_to(stage / "verdict.record")

            def read_only(*args):
                match args[:2]:
                    case ("ps", "-q"):
                        return "id" if launch.PROD in args[-1] else ""
                    case ("container", "inspect"):
                        self.assertEqual(args[-1], launch.PROD)
                        return json.dumps(
                            ["/models/deepseek-1214-packs/active-pack/step2/superset.ninfer"]
                        )
                    case ("volume" | "image", "inspect"):
                        return args[-1]
                    case _:
                        self.fail(f"dry-run issued a mutating command: {args}")

            cli = ["nsight-1214.sh", "--pack", "profile-pack", "--dry-run", "--until", "23:59"]
            output = io.StringIO()
            with (
                patch.multiple(
                    launch, CHECKOUT=root, ENGRAM_HOST=engram, LIBS=libs, docker=read_only
                ),
                patch("sys.argv", cli),
                patch.object(launch.time, "time", return_value=0),
                contextlib.redirect_stdout(output),
            ):
                with self.assertRaisesRegex(launch.LaunchError, "running; refusing"):
                    launch.main()
                cli.append("--stop-prod")
                launch.main()
            plan = output.getvalue()
            self.assertIn(f"Would stop: docker stop --time 60 {launch.PROD}", plan)
            self.assertIn("--pack active-pack --execute", plan)
            self.assertIn("--network none", plan)
            self.assertNotIn("--network-alias", plan)
            self.assertFalse((root / "profiles").exists())

    def test_deadline_removes_only_recorded_id_with_locks_held(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            locks = (root / "queue.lock", root / "gpu.lock")
            cid = "c" * 64
            removed = []

            def docker(*args, timeout):
                self.assertGreater(timeout, 0)
                if args[0] == "create":
                    Path(args[args.index("--cidfile") + 1]).write_text(cid)
                    return cid
                if args[0] == "start":
                    self.assertEqual(args[1:], (cid,))
                    signal.setitimer(signal.ITIMER_REAL, 0.02)
                    time.sleep(1)
                    self.fail("deadline did not interrupt startup")
                self.assertEqual(args, ("rm", "-f", cid))
                for lock in locks:
                    with lock.open("a") as competitor, self.assertRaises(BlockingIOError):
                        fcntl.flock(competitor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                removed.append(cid)

            saved = {
                sig: signal.getsignal(sig)
                for sig in (signal.SIGALRM, signal.SIGINT, signal.SIGTERM)
            }
            try:
                signal.signal(signal.SIGALRM, launch.stop_at_deadline)
                with (
                    patch.multiple(launch, LOCKS=locks, docker=docker),
                    contextlib.ExitStack() as stack,
                ):
                    launch.acquire_locks(stack)
                    with self.assertRaisesRegex(launch.LaunchError, "--until reached"):
                        launch.run_attempt(
                            root,
                            "/artifact",
                            root / "artifact",
                            ("image", "server", "pack"),
                            time.time() + 1,
                        )
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                for sig, original in saved.items():
                    signal.signal(sig, original)
            self.assertEqual(removed, [cid])

    def test_resume_promotes_a_flushed_capture_but_ignores_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for c in (1, 8):
                stage = root / f"attempt-test/c{c}"
                stage.mkdir(parents=True)
                (stage / "capture.nsys-rep").write_bytes(b"trace")
            (root / "attempt-test/c1/flushed").touch()
            metrics = dict(
                rounds=42,
                mean_ms=12,
                median_ms=11,
                p95_ms=15,
                helper_share=25,
                top_kernels=[("pair_mailbox_acquire_join", 25)],
            )
            with patch.object(launch, "analyze", return_value=metrics) as analyze:
                launch.resume_captures(root)
                launch.resume_captures(root)
            analyze.assert_called_once_with(root / "attempt-test/c1/capture.sqlite", 1)
            self.assertTrue((root / "c1/capture.nsys-rep").is_file())
            self.assertFalse((root / "c8").exists())
            summary = (root / "summary.md").read_text()
            self.assertIn("| 1 | 42 | 12.00 / 11.00 / 15.00 | 25.00%", summary)
            self.assertIn("| 8 | pending |", summary)


if __name__ == "__main__":
    unittest.main()
