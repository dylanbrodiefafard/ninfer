"""Own both GPU locks and the create/start/remove transaction for one arm."""

import fcntl
import json
import os
import re
import signal
import subprocess as sp
import sys
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryFile

HERE = Path(__file__).resolve().parent
LOCKS = (
    Path("/tmp/ninfer-gpu-queue.lock"),
    Path("/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock"),
)
UUID = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
HELPER_BUSY = tuple(
    Path(f"/sys/bus/pci/devices/{pci}/gpu_busy_percent") for pci in ("0000:03:00.0", "0000:16:00.0")
)
ARM_SECONDS = 16200
POLL_SECONDS = 1
DEVICE_LOCK_SECONDS = 18000  # Longer than a capped arm plus its teardown.
CID = re.compile(r"[0-9a-f]{64}")


class ArmExit(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def start(argv, *, stdout=None):
    # Python's lock descriptors are non-inheritable. A separate group lets cancellation
    # kill a stuck client and its local children without signalling the lock owner.
    return sp.Popen(argv, stdin=sp.DEVNULL, stdout=stdout, start_new_session=True)


def kill_client(job):
    try:
        with suppress(ProcessLookupError):
            os.killpg(job.pid, signal.SIGKILL)
        job.wait(timeout=1)
    except (OSError, sp.TimeoutExpired):
        return False
    return True


def capture(argv, seconds):
    # A file rather than a pipe also bounds the wait if a descendant holds stdout open.
    with TemporaryFile() as output:
        job = start(argv, stdout=output)
        try:
            rc = job.wait(timeout=seconds)
        except sp.TimeoutExpired:
            kill_client(job)
            raise
        output.seek(0)
        return rc, output.read().decode()


def docker(*args, seconds=5):
    return capture(["docker", *args], seconds)


def verify_container(cid, name):
    """Return whether the recorded ID exists; fail closed on a name mismatch or failed query."""
    rc, found = docker(
        "ps", "-a", "--no-trunc", "--filter", f"id={cid}", "--format", "{{.ID}} {{.Names}}"
    )
    if rc or found.strip() not in ("", f"{cid} {name}"):
        raise ValueError("container identity not verified")
    return bool(found.strip())


def teardown(cidfile, name, *, create_uncertain):
    try:
        cid = cidfile.read_text()
    except FileNotFoundError:
        # A failed create (e.g. a foreign client won the name) gives us no ID to touch.
        return not create_uncertain
    except (OSError, ValueError):
        return False
    if not cid:
        return not create_uncertain  # A failed create may leave an empty cidfile.
    if not CID.fullmatch(cid):
        return False
    stopped = False
    for _ in range(5):
        try:
            if not verify_container(cid, name):
                return True
            if not stopped:
                stopped = True
                docker("stop", "-t", "150", cid, seconds=155)
                if not verify_container(cid, name):
                    return True
            rc, _ = docker("rm", "-f", cid)
            if not rc:
                continue  # Confirm absence immediately after a successful remove.
        except (OSError, ValueError, sp.TimeoutExpired):
            pass  # Retry verification, never a destructive call against an unknown ID/name.
        time.sleep(POLL_SECONDS)
    try:
        return not verify_container(cid, name)
    except (OSError, ValueError, sp.TimeoutExpired):
        return False


def idle_sample():
    try:
        apps_rc, apps = capture(
            ["nvidia-smi", "-i", UUID, "--query-compute-apps=pid", "--format=csv,noheader"], 2
        )
        util_rc, util = capture(
            [
                "nvidia-smi",
                "-i",
                UUID,
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            2,
        )
        if apps_rc or util_rc or apps.strip() or int(util) != 0:
            return False
        # Sysfs reads enter the helper drivers and need a deadline too.
        helper_rc, busy = capture(["head", "-qn1", *HELPER_BUSY], 2)
        return not helper_rc and list(map(int, busy.split())) == [0, 0]
    except (OSError, ValueError, sp.TimeoutExpired):
        return False


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // (1024 * 1024)
    raise ArmExit(3, "host RAM sample unavailable")


class Arm:
    def __init__(self):
        self.interrupted = None

    def on_signal(self, signum, _frame):
        self.interrupted = signum

    def check_signal(self):
        if self.interrupted is not None:
            raise ArmExit(128 + self.interrupted, "signal; stopping")

    def acquire(self, fd, deadline):
        while True:
            self.check_signal()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise ArmExit(7, "device lock deadline") from None
                time.sleep(POLL_SECONDS)

    def admission(self):
        deadline = time.monotonic() + 900
        idle_since = last = None
        while time.monotonic() < deadline:
            self.check_signal()
            idle = idle_sample()
            now = time.monotonic()
            if not idle:
                idle_since = None
            elif idle_since is None or now - last > 2:
                idle_since = now
            elif now - idle_since >= 5:
                print("gpus idle", flush=True)
                if available_gib() < 25:
                    raise ArmExit(3, "host RAM below 25 GiB at admission")
                return
            last = now
            time.sleep(POLL_SECONDS)
        raise ArmExit(4, "GPUs not idle")

    def monitor(self, job):
        deadline = time.monotonic() + ARM_SECONDS
        while True:
            self.check_signal()
            if (rc := job.poll()) is not None:
                return rc if rc >= 0 else 128 - rc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ArmExit(124, "4.5 h cap; stopping")
            if available_gib() < 20:
                raise ArmExit(3, "host RAM below 20 GiB; stopping")
            time.sleep(min(POLL_SECONDS, remaining))

    def run_container(self, argv):
        try:
            rc, paths = capture([sys.executable, HERE / "cmd.py", "--write", *argv], 30)
            if rc:
                raise ArmExit(2, "arm command failed")
            command_path, cidfile, name = json.loads(paths)
            command = json.loads(Path(command_path).read_bytes())
        except (OSError, ValueError, sp.TimeoutExpired):
            raise ArmExit(2, "arm command unavailable") from None
        cidfile = Path(cidfile)
        self.check_signal()
        uncertain = True
        job = None
        try:
            rc, _ = capture(command, 30)
            uncertain = rc == 0
            if rc:
                raise ArmExit(5, "container create failed")
            cid = cidfile.read_text()
            if not CID.fullmatch(cid) or not verify_container(cid, name):
                raise ArmExit(5, "created container identity not verified")
            self.check_signal()
            job = start(["docker", "start", "--attach", cid])
            return self.monitor(job)
        except (OSError, ValueError, sp.TimeoutExpired):
            raise ArmExit(5, "container launch failed") from None
        finally:
            client_gone = job is None or job.poll() is not None or kill_client(job)
            if not teardown(cidfile, name, create_uncertain=uncertain):
                raise ArmExit(
                    9, "container removal not verified; inspect Docker before another arm"
                ) from None
            if not client_gone:
                raise ArmExit(8, "attached Docker client survived KILL") from None
            self.check_signal()

    def run(self, argv, *, locks=LOCKS):
        print("waiting for locks", flush=True)
        with ExitStack() as stack:
            queue, device = locks
            self.acquire(stack.enter_context(queue.open("a")).fileno(), None)
            self.acquire(
                stack.enter_context(device.open("a")).fileno(),
                time.monotonic() + DEVICE_LOCK_SECONDS,
            )
            print("locks acquired", flush=True)
            self.admission()
            return self.run_container(argv)


def main():
    os.umask(0o077)
    arm = Arm()
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, arm.on_signal)
    try:
        rc = arm.run(sys.argv[1:])
    except ArmExit as error:
        print(error, file=sys.stderr)
        rc = error.status
    except (OSError, ValueError):
        print("arm supervision failed", file=sys.stderr)
        rc = 7
    print(f"arm rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
