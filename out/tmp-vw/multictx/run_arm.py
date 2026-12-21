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
DOCKER_SOCKET = "/var/run/docker.sock"
ENGINE_VERSION = "29.1.3"
API = "/v1.52"
DOCKER = ("docker", "--host", f"unix://{DOCKER_SOCKET}")
CLIENT_ERRORS = (OSError, ValueError, sp.TimeoutExpired)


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


def engine_request(method, path):
    return [
        "curl",
        "--disable",
        "--unix-socket",
        DOCKER_SOCKET,
        "--noproxy",
        "*",
        "--silent",
        "--show-error",
        "--fail",
        "--request",
        method,
        f"http://localhost{path}",
    ]


def check_engine():
    try:
        rc, output = capture(engine_request("GET", "/version"), 5)
        if not rc and json.loads(output)["Version"] == ENGINE_VERSION:
            return
    except (*CLIENT_ERRORS, KeyError, TypeError):
        pass
    raise ArmExit(5, f"local Docker Engine {ENGINE_VERSION} is required for exact-ID requests")


def exact_request(method, cid, suffix=""):
    # In Moby 29.1.3, GetContainer tries a name before the ID-prefix index. Its
    # containerByIDIndexer stores ID + NUL, so the terminator makes the prefix exact.
    # reserveName disallows NUL, so this selector cannot resolve to a recycled name.
    # The API router URL-decodes the selector; do not substitute a plain ID on error.
    if not CID.fullmatch(cid):
        raise ValueError("invalid full container ID")
    return engine_request(method, f"{API}/containers/{cid}%00{suffix}")


def find_containers(owner):
    rc, found = capture(
        [*DOCKER, "ps", "-a", "--no-trunc", "--filter", f"label={owner}", "--format", "{{.ID}}"],
        5,
    )
    ids = set(found.splitlines())
    if rc or not all(CID.fullmatch(cid) for cid in ids):
        raise ValueError("container identity not verified")
    return ids


def teardown(owner, name, cid, *, may_have_started):
    # A client exit (including a positive status) need not acknowledge the daemon's
    # create. A known ID or a label match proves that the one create reached the daemon;
    # an empty sweep alone cannot rule out one that is still in flight.
    observed = {cid} if cid is not None else set()
    stop = cid if may_have_started else None
    for remaining in range(5, -1, -1):
        try:
            found = find_containers(owner)
        except CLIENT_ERRORS:
            found = None
        if found is not None:
            observed.update(found)
            if not found and observed:
                return
            if remaining:
                for owned in sorted(found):
                    if owned == stop:
                        stop = None
                        with suppress(*CLIENT_ERRORS):
                            capture(exact_request("POST", owned, "/stop?t=150"), 155)
                    with suppress(*CLIENT_ERRORS):
                        # Check the ownership sweep again even if the request fails or times out.
                        capture(exact_request("DELETE", owned, "?force=1"), 5)
        if remaining:
            time.sleep(POLL_SECONDS)
    identity = f"name={name!r}, label={owner!r}"
    if observed:
        identity += ", " + ", ".join(f"id={owned}" for owned in sorted(observed))
    else:
        identity += "; create may still be in flight"
    raise ArmExit(
        9, f"container removal not verified: {identity}; inspect Docker before another arm"
    )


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
                return rc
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
            command_path, owner, name = json.loads(paths)
            command = json.loads(Path(command_path).read_bytes())
        except (OSError, ValueError, sp.TimeoutExpired):
            raise ArmExit(2, "arm command unavailable") from None
        self.check_signal()
        check_engine()
        self.check_signal()
        cid = job = None
        may_have_started = False
        try:
            rc, output = capture([*DOCKER, *command[1:]], 30)
            if rc:
                raise ArmExit(5, "container create failed")
            if not CID.fullmatch(output.strip()):
                raise ArmExit(5, "invalid container create acknowledgement")
            cid = output.strip()
            if find_containers(owner) != {cid}:
                raise ArmExit(5, "created container identity not verified")
            self.check_signal()
            may_have_started = True
            rc, _ = capture(exact_request("POST", cid, "/start"), 30)
            if rc:
                raise ArmExit(5, "container start failed")
            print(f"container started: id={cid}, label={owner!r}", flush=True)
            with TemporaryFile() as output:
                job = start(exact_request("POST", cid, "/wait"), stdout=output)
                if self.monitor(job):
                    raise ArmExit(5, "container wait failed")
                output.seek(0)
                result = json.load(output)
            if (
                not isinstance(result, dict)
                or result.get("Error")
                or type(result.get("StatusCode")) is not int
            ):
                raise ArmExit(5, "container exit status unavailable")
            return result["StatusCode"]
        except CLIENT_ERRORS:
            raise ArmExit(5, "container launch failed") from None
        finally:
            client_gone = job is None or job.poll() is not None or kill_client(job)
            teardown(owner, name, cid, may_have_started=may_have_started)
            if not client_gone:
                raise ArmExit(8, "Docker wait client survived KILL") from None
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
