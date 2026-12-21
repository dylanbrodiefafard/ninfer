"""Independent flock custody and host-side PM6 handoff probes."""

import fcntl
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pm6_plan import publish

GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
KFD_PROCS = Path("/sys/class/kfd/kfd/proc")
DOCKER = ("docker", "--host", "unix:///var/run/docker.sock", "container")
CONTAINER_LABEL = "io.ninfer.workload=pm6"
IDENTITIES = Path("/tmp/claude-1000/s/926272966620/scratchpad/pm6-identities.json")
LOCKS = (
    Path("/tmp/ninfer-gpu-queue.lock"),
    Path("/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock"),
)
LOCK_WAIT = 120


def at(hour, minute):
    return datetime(2026, 12, 21, hour, minute, tzinfo=ZoneInfo("America/Chicago")).timestamp()


START, FIT_END, TERM, KILL, HANDOFF = at(5, 15), at(5, 20), at(9, 15), at(9, 17), at(9, 18)
HANDOFF_START, LEASE_END, PRODUCTION = at(9, 16), at(9, 19), at(9, 20)


class StopRun(Exception):
    pass


@contextmanager
def locks(paths, limit, *, clock=time.time, sleep=time.sleep):
    with ExitStack() as stack:
        files = []
        for path in paths:
            fd = stack.enter_context(path.open("r+"))
            deadline = min(limit, clock() + LOCK_WAIT)
            while clock() < deadline:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    sleep(min(0.25, max(0, deadline - clock())))
            else:
                raise StopRun(f"timed out acquiring {path.name}")
            files.append(fd)
        yield files


def pid_identity(pid):
    stat = Path(f"/proc/{pid}/stat").read_text()
    fields = stat.rsplit(") ", 1)[1].split()
    return {"pid": pid, "start_ticks": int(fields[19]), "pgid": int(fields[2])}


def same_pid(identity):
    try:
        return pid_identity(identity["pid"])["start_ticks"] == identity["start_ticks"]
    except FileNotFoundError:
        return False


def own_cgroup():
    membership = Path("/proc/self/cgroup").read_text().strip()
    if not membership.startswith("0::/") or "\n" in membership:
        raise StopRun("PM6 requires cgroup v2")
    return Path("/sys/fs/cgroup") / membership[4:]


def await_release(channel, deadline, *, clock=time.time, wait=select.select):
    # EOF or a broken control socket is not permission to unlock early. Poll the wall
    # clock even after disconnect, so a wall-clock adjustment cannot extend the lease.
    connected = True
    while (remaining := deadline - clock()) > 0:
        try:
            readable, _, _ = wait([channel] if connected else [], [], [], min(1, remaining))
            if readable:
                reply = channel.recv(2)
                if reply == b"R" and clock() < deadline:
                    return True
                connected = bool(reply)
        except OSError:
            connected = False
    return False


class LeaseExpired(Exception):
    pass


def expire_lease(_sig, _frame):
    raise LeaseExpired


def publish_launch(path, inventory):
    # Serialize only the initial publication, before opening either GPU lock. A failed
    # publication cannot leave a new lease busy or overwrite an unresolved run's IDs.
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            previous = json.loads(path.read_text())
        except FileNotFoundError:
            pass
        else:
            if not previous["verified"] or any(
                same_pid(previous[key]) for key in ("driver", "keeper")
            ):
                raise StopRun(f"unresolved PM6 identity record: inspect {path}")
        publish(path, inventory)
    finally:
        os.close(fd)


def keep_locks(channel, paths, admit_by, deadline, identities, driver):
    # This sibling service owns both descriptors independently of the driver and workers.
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    signal.signal(signal.SIGALRM, expire_lease)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    signal.setitimer(signal.ITIMER_REAL, max(0.000001, deadline - time.time()))
    try:
        worker_slice = own_cgroup().parent
        if worker_slice.name != "app.slice":
            raise StopRun("PM6 keeper is outside the worker units' app.slice")
        publish_launch(
            identities,
            {
                "window": START,
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "driver": driver,
                "keeper": pid_identity(os.getpid()),
                "worker_slice": str(worker_slice),
                "units": {},
                "container_ids": [],
                "container_labels": [CONTAINER_LABEL],
                "verified": False,
            },
        )
        with locks(paths, admit_by):
            # A disconnected driver does not authorize an early release.
            with suppress(OSError):
                channel.sendall(b"READY")
            if await_release(channel, deadline):
                return 0
    except LeaseExpired:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    # No filesystem writes or GPU calls are required to drop custody. Journal only after
    # both lock descriptors are closed, so logging cannot extend the lease.
    print(
        "CRITICAL: PM6 hard lease cutoff (09:19 CST): locks released, GPU IDLENESS UNVERIFIED",
        file=sys.stderr,
        flush=True,
    )
    return 1


class Custody:
    """Use a separately supervised service as the sole owner of the two flock descriptors."""

    def __init__(self, paths, admit_by, deadline, identities=IDENTITIES):
        self.identities = identities
        self.units = {}
        driver = pid_identity(os.getpid())
        self.channel, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            with peer:
                # A bidirectional fd 0 carries only keeper control; diagnostics go to the journal.
                self.client = subprocess.Popen(
                    [
                        "systemd-run",
                        "--user",
                        "--quiet",
                        "--wait",
                        "--pipe",
                        "--collect",
                        "--slice=app.slice",
                        f"--unit=ninfer-gpu-lease-pm6-{uuid.uuid4().hex}.service",
                        "systemd-cat",
                        "-t",
                        "ninfer-pm6-keeper",
                        "--stderr-priority=crit",
                        sys.executable,
                        __file__,
                        str(admit_by),
                        str(deadline),
                        str(identities),
                        json.dumps(driver),
                        *map(str, paths),
                    ],
                    stdin=peer,
                    start_new_session=True,
                )
            self.channel.settimeout(max(0.001, min(2 * LOCK_WAIT + 5, admit_by - time.time() + 5)))
            reply = self.channel.recv(4096)
            if reply != b"READY":
                raise StopRun(
                    f"PM6 keeper did not acknowledge custody: {reply.decode(errors='replace').strip()}"
                )
            self.inventory = json.loads(identities.read_text())
        except BaseException:
            self.channel.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.channel.close()

    def record(self):
        publish(
            self.identities,
            {**self.inventory, "units": self.units},
        )

    def release(self, deadline):
        """Called only with a verified handoff; wait for the service to relinquish the locks."""
        if time.time() >= deadline:
            raise StopRun("PM6 verification missed the handoff deadline")
        self.inventory["verified"] = True
        self.record()
        self.channel.sendall(b"R")
        if self.client.wait(timeout=max(0, deadline - time.time())) != 0:
            raise StopRun("PM6 keeper did not acknowledge the verified handoff")


def bounded_command(args, seconds):
    # Keep probes in the interlock's process group for the independent outer cutoff.
    return ["timeout", "--foreground", "--signal=KILL", f"{max(0.000001, seconds):.6f}s", *args]


def query(args, deadline):
    remaining = deadline - time.time()
    if remaining <= 0:
        raise StopRun("PM6 handoff probe is out of time")
    seconds = min(2, remaining)
    return subprocess.check_output(
        bounded_command(args, seconds),
        stdin=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=seconds + 0.1,
    )


def container_ids(deadline, *, label=None, run=query):
    filters = ["--filter", f"label={label}"] if label is not None else []
    output = run([*DOCKER, "ls", "--all", "--no-trunc", "--format", "{{.ID}}", *filters], deadline)
    found = set(output.splitlines())
    if any(not re.fullmatch(r"[0-9a-f]{64}", cid) for cid in found):
        raise StopRun("inconclusive Docker container inventory")
    return found


def containers_absent(custody, deadline, *, run=query):
    # Native PM6 creates no containers. Seeing the label is a clearance failure,
    # never evidence of ownership to publish in the identity record.
    owned = set(custody.inventory["container_ids"])
    return not (
        container_ids(deadline, label=CONTAINER_LABEL, run=run)
        or (owned and container_ids(deadline, run=run) & owned)
    )


def nvidia_idle(deadline, *, run=query):
    active = run(
        ["nvidia-smi", "--id", GPU, "--query-compute-apps=pid", "--format=csv,noheader"], deadline
    )
    return not active.strip()


def kfd_idle(proc=KFD_PROCS):
    # ROCm SMI reports KFD compute contexts. Inspect that host inventory directly so neither
    # device visibility env vars nor a PCI-index translation can hide a client. Require no
    # KFD compute client anywhere, which covers both R9700s even with the integrated GPU present.
    return not any(entry.name.isdecimal() for entry in proc.iterdir())


def verify_handoff(
    settled,
    containers,
    nvidia,
    kfd,
    deadline,
    *,
    clock=time.time,
    elapsed=time.monotonic,
    sleep=time.sleep,
    log=sys.stderr,
):
    """Require five monotonic seconds of clean samples after all PM6 process waits."""
    idle_since = None
    last_issue = None
    while clock() < deadline:
        try:
            if not settled(deadline):
                issue = "PM6 process teardown unconfirmed"
            else:
                # Check both vendors per sample, even if one reports a client.
                absent = containers(deadline)
                nv_idle = nvidia(deadline)
                amd_idle = kfd()
                issue = (
                    None
                    if absent and nv_idle and amd_idle
                    else (
                        f"containers absent={absent}, 5090 idle={nv_idle}, R9700s idle={amd_idle}"
                    )
                )
        except (OSError, subprocess.SubprocessError, StopRun) as exc:
            issue = str(exc)
        if issue is None:
            now = elapsed()
            if idle_since is None:
                idle_since = now
            if now - idle_since >= 5 and clock() < deadline:
                return
        else:
            idle_since = None
            if issue != last_issue:
                print(f"PM6 handoff: {issue}", file=log, flush=True)
        last_issue = issue
        sleep(max(0, min(1, deadline - clock())))
    raise StopRun("handoff unverified by the deadline; GPU clearance denied")


if __name__ == "__main__":
    os.umask(0o077)
    # systemd-cat gives the keeper its own journal socket. Logging must not delay exit.
    os.set_blocking(sys.stderr.fileno(), False)
    if sys.argv[1] != "--keeper":
        # A separate process enforces the lease even if the keeper cannot handle SIGALRM.
        remaining = float(sys.argv[2]) - time.time()
        if remaining <= 0:
            sys.exit(1)
        os.execvp(
            "timeout",
            bounded_command([sys.executable, __file__, "--keeper", *sys.argv[1:]], remaining),
        )
    admit_by, deadline, identities, driver, *paths = sys.argv[2:]
    with socket.socket(fileno=0) as channel:
        try:
            sys.exit(
                keep_locks(
                    channel,
                    tuple(map(Path, paths)),
                    float(admit_by),
                    float(deadline),
                    Path(identities),
                    json.loads(driver),
                )
            )
        except (OSError, StopRun, KeyError, ValueError) as exc:
            print(f"PM6 keeper: {exc}", file=sys.stderr, flush=True)
            sys.exit(1)
