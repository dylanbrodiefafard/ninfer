"""CPU checks for the production profile's guard, workload, and resume boundary."""

import contextlib
import fcntl
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from functools import partial
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import nsight_1214 as launch
import nsight_capture_1214 as worker

TELEMETRY = "/src/out/serve/deepseek-1214/active-pack/2026-12-21T145527.358993574Z-9ed34711781c"
PRODUCTION_ARGV = [
    launch.SERVER,
    "/models/deepseek-1214-packs/active-pack/step2/superset.ninfer",
    *["--expert-profile", "decomp"],
    "--ngram-table",
    launch.ENGRAM,
    *[
        "--ngram-ram-capacity",
        "4096",
        "--expert-helper-pci",
        "0000:03:00.0",
        "--expert-helper-pci",
        "0000:16:00.0",
    ],
    *[
        "--expert-residency",
        "static",
        "--spec",
        "dspark",
        "--adaptive-draft",
        "--prefill-mode",
        "replay",
    ],
    "--expert-route-profile",
    f"{TELEMETRY}/deepseek-expert-route-profile.json",
    "--speculation-log",
    f"{TELEMETRY}/deepseek-speculation.jsonl",
    *["--host", "0.0.0.0", "--port", "8002", "--model-id", "deepseek", "--max-concurrency", "16"],
    *[
        "--max-context",
        "262144",
        "--kv-capacity",
        "2970000",
        "--kv-ram-capacity",
        "6144",
        "--kv-ram-system-prompts",
        "16",
    ],
    *[
        "--default-thinking-token-budget",
        "8192",
        "--pending-timeout-ms",
        "900000",
        "--default-max-tokens",
        "32768",
    ],
    *[
        "--temperature",
        "1.0",
        "--top-p",
        "1.0",
        "--no-p-less-sampling",
        "--request-log-jsonl",
        "/dev/fd/3",
    ],
]
CID = "c" * 64
PINS = ("sha256:" + "a" * 64, "b" * 64, "d" * 64)


def write_manifest(incidents, pack, stamp):
    incident = incidents / pack / stamp
    incident.mkdir(parents=True)
    argv = [
        arg.replace("active-pack", pack).replace(Path(TELEMETRY).name, stamp)
        for arg in PRODUCTION_ARGV
    ]
    manifest = incident / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "pack": pack,
                "artifact_path": argv[1],
                "server_argv": argv,
                "image_id": PINS[0],
                "server_sha256": PINS[1],
                "artifact_sha256": PINS[2],
                "engram_sha256": launch.ENGRAM_SHA,
                "build_volume": launch.BUILD_VOLUME,
                "build_subpath": launch.BUILD_SUBPATH,
            }
        )
    )
    return manifest


# Only the command boundary is faked. The client, detached guard, and tests use real flocks.
FAKE_COMMAND = r"""
import json
import os
import sys
import time
from pathlib import Path
root = Path(os.environ["NSIGHT_TEST_ROOT"])
args = sys.argv[1:]
cid = "c" * 64
match Path(sys.argv[0]).name, args:
    case "docker", ["ps", "-q", "--filter", _]:
        pass
    case "docker", ["create", "--cidfile", path, *_]:
        Path(path).write_text(cid)
        (root / "present").touch()
    case "docker", ["start", target] if target == cid:
        identity, = root.glob("attempt-*/identity.json")
        record = json.loads(identity.read_text())
        assert record["container_id"] == target and record["guard_pid"] == os.getppid()
        (root / "started").touch()
    case "docker", ["exec", target, "python3", "-B", _, "capture", concurrency, _] if target == cid:
        identity, = root.glob("attempt-*/identity.json")
        assert json.loads(identity.read_text())["lease_until"] is None
        (root / f"captured-{concurrency}").touch()
    case "docker", ["rm", "-f", target] if target == cid:
        (root / "removal").touch()
        if (root / "rm-fails").exists():
            print("removal unavailable", file=sys.stderr)
            sys.exit(1)
        (root / "present").unlink(missing_ok=True)
    case "docker", ["container", "ls", "--all", "--no-trunc", "--filter", target, "--format", "{{.ID}}\t{{.State}}"] if target == f"id={cid}":
        (root / "checked-id").touch()
        if (root / "query-hangs").exists():
            time.sleep(5)
        if (root / "present").exists():
            state = "exited" if (root / "stopped").exists() else "running"
            print(f"{cid}\t{state}")
    case "nvidia-smi", [device, "--query-compute-apps=pid", "--format=csv,noheader,nounits"] if device.startswith("--id=GPU-"):
        (root / "checked-primary").touch()
        if (root / "primary-busy").exists():
            print("12345")
    case "amd-smi", ["process", "-g", "0000:03:00.0", "0000:16:00.0", "--json"]:
        empty = [{"process_info": "No running processes detected"}]
        busy = [{"process_info": {"pid": 12345}}] if (root / "helper-busy").exists() else empty
        print(json.dumps([{"gpu": 0, "process_list": empty}, {"gpu": 1, "process_list": busy}]))
        (root / "checked-helpers").touch()
    case _:
        sys.exit(f"unexpected command: {sys.argv}")
"""

CLIENT = r"""
import signal
import sys
import time
from pathlib import Path
import nsight_1214 as launch

root = Path(sys.argv[1])
launch.LOCKS = (root / "queue.lock", root / "gpu.lock")

mode = sys.argv[2]

def ready(_cid):
    if mode in ("failure", "stopped"):
        raise launch.LaunchError("startup failed")
    if mode == "too-short":
        time.sleep(1.3)
    elif mode != "complete":
        time.sleep(30)

launch.wait_ready = ready
launch.publish_capture = lambda *_: None  # The fake capture command has no report to analyze.
until = None
if mode in ("deadline", "hard"):
    launch.CAPTURE_TIMEOUT = 1
    until = time.time() + 2
elif mode == "too-short":
    launch.CAPTURE_TIMEOUT = 2
    until = time.time() + 3
if mode in ("hard", "hard-ordinary"):
    launch.CLEANUP_GRACE = 2
signal.signal(signal.SIGALRM, launch.stop_at_deadline)
if mode == "deadline":
    signal.setitimer(signal.ITIMER_REAL, until - time.time())
manifest = root / "incidents/active-pack/2026-12-21T145527.358993574Z-9ed34711781c/manifest.json"
manifest.parent.mkdir(parents=True)
manifest.touch()
try:
    launch.run_attempt(
        root, ["/server", "/artifact"], "/telemetry", root / "artifact",
        ("image", "server", "pack"), until, manifest,
    )
except launch.LaunchError as exc:
    sys.exit(str(exc))
"""


class WorkloadTest(unittest.TestCase):
    def stream(self, concurrency, index, cached_tokens):
        chunks = [b'data: {"choices":[{"delta":{"content":"text"}}],"usage":null}\n\n'] * 4
        if cached_tokens is not None:
            usage = {"usage": {"prompt_tokens_details": {"cached_tokens": cached_tokens}}}
            chunks.append(f"data: {json.dumps(usage)}\n\n".encode())
        chunks.append(b"data: [DONE]\n\n")
        response = io.BytesIO(b"".join(chunks))
        response.status = 200
        ready = threading.Event()
        with patch.object(worker.http.client, "HTTPConnection") as connect:
            conn = connect.return_value
            conn.getresponse.return_value = response
            result = worker.stream_request(
                concurrency, index, threading.Barrier(1), ready, threading.Event()
            )
        self.assertEqual(result, (4, 0))
        self.assertTrue(ready.is_set())
        method, path, payload, _ = conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        return json.loads(payload)

    def test_request_shape_and_cold_prefixes(self):
        prefixes = set()
        for concurrency in worker.CONCURRENCIES:
            for index in range(concurrency):
                body = self.stream(concurrency, index, 0)
                self.assertNotIn("cache_write", body)
                self.assertEqual(body["ninfer"], {"cache_write": False})
                self.assertIs(body["ninfer"]["cache_write"], False)
                self.assertIs(body["stream_options"]["include_usage"], True)
                prefix = body["messages"][0]["content"].split(". ", 1)[0]
                self.assertNotIn(prefix, prefixes)
                prefixes.add(prefix)
        self.assertEqual(self.stream(8, 0, 0), self.stream(8, 0, 0))

    def test_missing_or_nonzero_usage_fails_the_stream(self):
        for count, error in ((None, "missing prefix reuse usage"), (1, "expected zero cached")):
            with self.subTest(count=count), self.assertRaisesRegex(RuntimeError, error):
                self.stream(1, 0, count)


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

            incidents = root / "incidents"
            manifest = write_manifest(incidents, "active-pack", Path(TELEMETRY).name)
            older = write_manifest(
                incidents, "profile-pack", "2026-12-20T145527.000000000Z-9ed34711781c"
            )

            live_argv = list(PRODUCTION_ARGV)

            def read_only(*args):
                match args[:2]:
                    case ("ps", "-q"):
                        return "id" if launch.PROD in args[-1] else ""
                    case ("container", "inspect"):
                        self.assertEqual(args[-1], launch.PROD)
                        return "\n".join(map(json.dumps, (CID, True, ["wrapper"] * 9 + live_argv)))
                    case ("volume" | "image", "inspect"):
                        return args[-1]
                    case _:
                        self.fail(f"dry-run issued a mutating command: {args}")

            cli = [
                "nsight-1214.sh",
                "--pack",
                "profile-pack",
                "--dry-run",
                "--production-manifest",
                str(manifest),
            ]
            output = io.StringIO()
            with (
                patch.multiple(
                    launch,
                    CHECKOUT=root,
                    INCIDENTS=incidents,
                    ENGRAM_HOST=engram,
                    LIBS=libs,
                    docker=read_only,
                ),
                patch("sys.argv", cli),
                patch.object(launch.time, "time", return_value=0),
                contextlib.redirect_stdout(output),
            ):
                with self.assertRaisesRegex(launch.LaunchError, "running; refusing"):
                    launch.main()
                cli.append("--stop-prod")
                with self.assertRaisesRegex(launch.LaunchError, "--pack must match"):
                    launch.main()
                cli[-2] = str(older)
                with self.assertRaisesRegex(
                    launch.LaunchError, "not the latest production manifest"
                ):
                    launch.main()
                cli[-2] = str(manifest)
                cli.extend(["--pack-override", "profile-pack"])
                live_argv.append("--other")
                with self.assertRaisesRegex(launch.LaunchError, "argv differs"):
                    launch.main()
                live_argv.pop()
                launch.main()
                cli.extend(["--until", "23:59"])
                launch.main()
            plan = output.getvalue()
            self.assertIn(f"Would stop: docker stop --time 60 {CID}", plan)
            self.assertIn("--pack active-pack --execute", plan)
            self.assertIn("--network none", plan)
            self.assertIn("Capture cutoff: none", plan)
            self.assertIn("Lock cutoff:", plan)
            self.assertIn(f"src={artifact},dst={PRODUCTION_ARGV[1]},readonly", plan)
            self.assertIn(shlex.join(PRODUCTION_ARGV), plan)
            self.assertNotIn("--network-alias", plan)
            self.assertFalse((root / "profiles").exists())

    def test_same_pack_reuses_every_production_arg_with_private_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            manifest = write_manifest(attempt, "active-pack", Path(TELEMETRY).name)
            argv, telemetry, pins = launch.production_invocation(manifest)
            command = launch.create_argv(argv, telemetry, attempt / "artifact", pins, attempt, 0)
            self.assertEqual(command[-len(PRODUCTION_ARGV) :], PRODUCTION_ARGV)
            binds = [value for flag, value in pairwise(command) if flag == "--mount"]
            self.assertEqual(
                [bind for bind in binds if f"dst={TELEMETRY}" in bind],
                [f"type=bind,src={attempt / 'telemetry'},dst={TELEMETRY}"],
            )

    def wait_for(self, predicate):
        deadline = time.monotonic() + 12
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail("timed out waiting for guard progress")
            time.sleep(0.02)

    def check_locks_held(self, root):
        for name in ("queue.lock", "gpu.lock"):
            with (root / name).open("a") as fd, self.assertRaises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def locks_available(self, root):
        with contextlib.ExitStack() as stack:
            for name in ("queue.lock", "gpu.lock"):
                fd = stack.enter_context((root / name).open("a"))
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
        return True

    def fake_commands(self, root):
        for name in ("docker", "nvidia-smi", "amd-smi"):
            script = root / name
            script.write_text(f"#!{sys.executable}\n{FAKE_COMMAND}")
            script.chmod(0o700)
        return dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", NSIGHT_TEST_ROOT=str(root))

    def test_guard_keeps_both_locks_until_container_stopped_or_gone_and_gpus_idle(self):
        for mode in ("deadline", "failure", "stopped", "sigkill"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                primary, helper, present = (
                    root / name for name in ("primary-busy", "helper-busy", "present")
                )
                primary.touch()
                helper.touch()
                if mode in ("failure", "stopped"):
                    (root / "rm-fails").touch()
                with subprocess.Popen(
                    [sys.executable, "-B", "-c", CLIENT, str(root), mode],
                    cwd=Path(launch.__file__).parent,
                    env=self.fake_commands(root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as proc:
                    try:
                        self.wait_for((root / "started").exists)
                        if mode == "sigkill":
                            proc.kill()
                        self.wait_for((root / "checked-id").exists)
                        self.check_locks_held(root)
                        if mode == "failure":
                            self.assertTrue(present.is_file())
                            self.assertFalse((root / "checked-primary").exists())
                            (
                                root / "rm-fails"
                            ).unlink()  # Daemon recovers; guard must retry removal.
                        if mode == "stopped":
                            (
                                root / "stopped"
                            ).touch()  # The watchdog stops it; removal still fails.
                        self.wait_for((root / "checked-primary").exists)
                        self.check_locks_held(root)
                        self.assertFalse((root / "checked-helpers").exists())
                        primary.unlink()
                        self.wait_for((root / "checked-helpers").exists)
                        self.check_locks_held(root)
                        helper.unlink()
                        self.wait_for(partial(self.locks_available, root))
                        _, stderr = proc.communicate(timeout=5)
                        if mode == "deadline":
                            self.assertNotEqual(proc.returncode, 0)
                            self.assertIn("--until reached", stderr)
                        self.assertEqual(present.exists(), mode == "stopped")
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                        for marker in (present, primary, helper, root / "rm-fails"):
                            marker.unlink(missing_ok=True)
                        self.wait_for(partial(self.locks_available, root))

    def test_hard_lease_releases_locks_with_a_hung_probe_in_both_modes(self):
        self.assertEqual(launch.CLEANUP_GRACE, 240)
        for mode in ("hard", "hard-ordinary"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "rm-fails").touch()
                (root / "query-hangs").touch()
                with subprocess.Popen(
                    [sys.executable, "-B", "-c", CLIENT, str(root), mode],
                    cwd=Path(launch.__file__).parent,
                    env=self.fake_commands(root),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ) as proc:
                    try:
                        self.wait_for((root / "started").exists)
                        (identity,) = root.glob("attempt-*/identity.json")
                        initial = json.loads(identity.read_text())
                        if mode == "hard-ordinary":
                            self.assertIsNone(initial["lease_until"])
                            proc.kill()  # Ordinary captures have no timer until cleanup starts.
                        else:
                            proc.send_signal(launch.signal.SIGSTOP)
                        self.wait_for((root / "checked-id").exists)
                        self.check_locks_held(root)
                        record = json.loads(identity.read_text())
                        self.assertEqual(record["container_id"], CID)
                        self.assertNotEqual(record["guard_pid"], proc.pid)
                        self.assertEqual(
                            record["guard_start_ticks"], launch.start_ticks(record["guard_pid"])
                        )
                        if mode == "hard":
                            self.assertEqual(record["lease_until"], initial["lease_until"])
                        self.wait_for(partial(self.locks_available, root))
                        self.assertLess(time.time(), record["lease_until"] + 1)
                        log = identity.with_name("guard.log")
                        self.wait_for(lambda log=log: "Recovery command:" in log.read_text())
                        self.assertIn("CRITICAL: Nsight hard lease cutoff", log.read_text())
                        self.assertIn(f"Cleanup command: docker rm -f {CID}", log.read_text())
                        self.assertTrue((root / "present").exists())
                    finally:
                        if proc.poll() is None:
                            proc.kill()

    def test_capture_admission_with_and_without_cutoff(self):
        watchdog = subprocess.run(
            ["/bin/sh", "-ec", launch.WATCHDOG, "sh", "", "printf ready"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        self.assertEqual(watchdog.stdout, "ready")
        for mode in ("complete", "too-short"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                result = subprocess.run(
                    [sys.executable, "-B", "-c", CLIENT, str(root), mode],
                    cwd=Path(launch.__file__).parent,
                    env=self.fake_commands(root),
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                self.assertTrue((root / "started").exists(), result.stderr)
                self.assertTrue(self.locks_available(root))
                captured = {p.name for p in root.glob("captured-*")}
                if mode == "complete":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(captured, {f"captured-{c}" for c in worker.CONCURRENCIES})
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("not enough time before --until", result.stderr)
                    self.assertFalse(captured)

    def test_recovery_targets_only_the_recorded_id_and_matching_guard_process(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as proc,
        ):
            try:
                identity = Path(directory) / "identity.json"
                ticks = launch.start_ticks(proc.pid)
                record = dict(
                    guard_pid=proc.pid,
                    guard_start_ticks=ticks + 1,
                    boot_id=launch.boot_id(),
                    container_id=CID,
                    lease_until=time.time() + 60,
                )
                with (
                    patch.object(launch, "docker") as docker,
                    patch.object(launch, "verify_cleanup") as verify,
                ):
                    identity.write_text(json.dumps(record))
                    with self.assertRaisesRegex(launch.LaunchError, "only allowed after"):
                        launch.recover(identity)
                    docker.assert_not_called()
                    record.update(lease_until=None, guard_start_ticks=ticks)
                    identity.write_text(json.dumps(record))
                    with self.assertRaisesRegex(launch.LaunchError, "no cleanup lease has started"):
                        launch.recover(identity)
                    docker.assert_not_called()
                    record.update(lease_until=time.time() - 1, guard_start_ticks=ticks + 1)
                    identity.write_text(json.dumps(record))
                    launch.recover(identity)
                    docker.assert_called_once_with("rm", "-f", CID)
                    verify.assert_called_once_with(CID)
                    self.assertIsNone(proc.poll())
                    record["guard_start_ticks"] = ticks
                    identity.write_text(json.dumps(record))
                    launch.recover(identity)
                    self.assertEqual(proc.wait(timeout=2), -launch.signal.SIGKILL)
            finally:
                if proc.poll() is None:
                    proc.kill()

    def test_resume_identity_changes_with_effective_launcher_trace_flags(self):
        identity = launch.resume_identity(PINS, PRODUCTION_ARGV)
        self.assertEqual(launch.resume_identity(PINS, list(PRODUCTION_ARGV)), identity)
        for old, new in (
            ("--trace=cuda,nvtx", "--trace=cuda,nvtx,osrt"),
            ("--cuda-graph-trace=node", "--cuda-graph-trace=graph"),
            ("--trace=cuda,nvtx", "--trace=cuda,nvtx --sample=none"),
        ):
            with (
                self.subTest(flag=new),
                patch.object(launch, "BOOT", launch.BOOT.replace(old, new)),
            ):
                self.assertNotEqual(launch.resume_identity(PINS, PRODUCTION_ARGV), identity)
        with patch.object(launch, "SESSION", "other-session"):
            self.assertNotEqual(launch.resume_identity(PINS, PRODUCTION_ARGV), identity)

    def test_resume_promotes_a_flushed_capture_but_ignores_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for c in (1, 8):
                stage = root / f"attempt-test/c{c}"
                stage.mkdir(parents=True)
                (stage / "capture.nsys-rep").write_bytes(b"trace")
            (root / "attempt-test/c1/flushed").write_text("[0]\n")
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
            self.assertIn("Prefix reuse (cached tokens)", summary)
            self.assertIn("| 1 | 0 | 42 | 12.00 / 11.00 / 15.00 | 25.00%", summary)
            self.assertIn("| 8 | pending |", summary)

    def test_resume_rejects_unverified_cold_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "attempt-test/c1"
            stage.mkdir(parents=True)
            for receipt in ("[]", "[1]"):
                with self.subTest(receipt=receipt):
                    (stage / "flushed").write_text(receipt)
                    with self.assertRaisesRegex(launch.LaunchError, "expected zero cached tokens"):
                        launch.resume_captures(root)
                    self.assertTrue((stage / "rejected").is_file())
                    self.assertFalse((root / "c1").exists())


if __name__ == "__main__":
    unittest.main()
