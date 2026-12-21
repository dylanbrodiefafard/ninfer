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
from pathlib import Path

from pm6_plan import publish

GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
KFD_PROCS = Path("/sys/class/kfd/kfd/proc")
DOCKER = ("docker", "--host", "unix:///var/run/docker.sock", "container", "ls")
CONTAINER_LABEL = "label=io.ninfer.workload=pm6"
SCRATCH = Path("/tmp/claude-1000/s/926272966620/scratchpad")
ACTIVE = SCRATCH / "pm6-ACTIVE"
HOLDING = SCRATCH / "pm6-HOLDING-LOCKS"
LOCK_WAIT = 120


class StopRun(Exception):
    pass


@contextmanager
def locks(paths, limit, *, clock=time.time, sleep=time.sleep):
    with ExitStack() as stack:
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
        yield


def pid_identity(pid):
    stat = Path(f"/proc/{pid}/stat").read_text()
    return {"pid": pid, "start_ticks": int(stat.rsplit(") ", 1)[1].split()[19])}


def own_cgroup():
    membership = Path("/proc/self/cgroup").read_text().strip()
    if not membership.startswith("0::/") or "\n" in membership:
        raise StopRun("PM6 requires cgroup v2")
    return Path("/sys/fs/cgroup") / membership[4:]


def await_release(channel, deadline, *, clock=time.time, wait=select.select):
    remaining = max(0, deadline - clock())
    readable, _, _ = wait([channel], [], [], remaining)
    return bool(readable) and channel.recv(2) == b"R" and clock() < deadline


def keep_locks(channel, paths, admit_by, deadline, active, marker, driver_pid):
    # This service is a sibling of the driver and every worker, not a descendant in their
    # cgroups. It is the sole flock owner. A control message must never be mistaken for EOF.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    worker_slice = own_cgroup().parent
    if worker_slice.name != "app.slice":
        raise StopRun("PM6 keeper is outside the worker units' app.slice")
    with locks(paths, admit_by):
        if marker.exists() or active.exists():
            raise StopRun(f"unresolved PM6 custody record: inspect {marker} and {active}")
        inventory = {
            "driver": pid_identity(driver_pid),
            "keeper": pid_identity(os.getpid()),
            "worker_slice": str(worker_slice),
            "units": {},
            "container_ids": [],
        }
        publish(active, inventory)
        try:
            channel.sendall(b"READY")
            if await_release(channel, deadline):
                active.unlink()
                return 0
        except OSError:
            # The driver can die at any point after receiving READY, including during send.
            pass
        while True:
            try:
                # Retain the original PID identities if the live record is unavailable.
                with suppress(FileNotFoundError, ValueError):
                    inventory = json.loads(active.read_text())
                publish(
                    marker,
                    {
                        **inventory,
                        "error": "PM6 HOLDING BOTH GPU LOCKS: HANDOFF NOT VERIFIED; DO NOT START PRODUCTION",
                    },
                )
                break
            except OSError:
                time.sleep(1)
        # Ordinary cancellation cannot unlock. An operator must independently verify the
        # handoff before sending SIGKILL to this exact keeper PID, never to a name or group.
        while True:
            signal.pause()


class Custody:
    """Use a separately supervised service as the sole owner of the two flock descriptors."""

    def __init__(self, paths, admit_by, deadline, active=ACTIVE, marker=HOLDING):
        self.active = active
        self.units = {}
        self.container_ids = set()
        self.channel, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            with peer:
                # --pipe sends the connected socket to systemd as fd 2; use it bidirectionally
                # so a missing driver is observable even if the systemd-run client survives.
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
                        sys.executable,
                        __file__,
                        str(admit_by),
                        str(deadline),
                        str(active),
                        str(marker),
                        str(os.getpid()),
                        *map(str, paths),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=peer,
                    start_new_session=True,
                )
            self.channel.settimeout(max(0.001, min(2 * LOCK_WAIT + 5, admit_by - time.time() + 5)))
            reply = self.channel.recv(4096)
            if reply != b"READY":
                raise StopRun(
                    f"PM6 keeper did not acknowledge custody: {reply.decode(errors='replace').strip()}"
                )
            self.inventory = json.loads(active.read_text())
        except BaseException:
            self.channel.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.channel.close()

    def record(self):
        publish(
            self.active,
            {
                **self.inventory,
                "units": self.units,
                "container_ids": sorted(self.container_ids),
            },
        )

    def release(self, deadline):
        """Called only with a verified handoff; wait for the service to relinquish the locks."""
        if time.time() >= deadline:
            raise StopRun("PM6 verification missed the handoff deadline")
        self.channel.sendall(b"R")
        if self.client.wait(timeout=max(0, deadline - time.time())) != 0:
            raise StopRun("PM6 keeper did not acknowledge the verified handoff")


def query(args, deadline):
    remaining = deadline - time.time()
    if remaining <= 0:
        raise StopRun("PM6 handoff probe is out of time")
    return subprocess.check_output(
        args, stdin=subprocess.DEVNULL, text=True, timeout=min(2, remaining)
    )


def containers_absent(custody, deadline, *, run=query):
    def ids(*filters):
        output = run([*DOCKER, "--all", "--no-trunc", "--format", "{{.ID}}", *filters], deadline)
        found = set(output.splitlines())
        if any(not re.fullmatch(r"[0-9a-f]{64}", cid) for cid in found):
            raise StopRun("inconclusive Docker container inventory")
        return found

    # PM6 launches native units, not containers. Check the reserved label (including stopped
    # containers), and keep checking any discovered full IDs independently of the label.
    labelled = ids("--filter", CONTAINER_LABEL)
    if not labelled <= custody.container_ids:
        custody.container_ids.update(labelled)
        custody.record()
    present = ids() & custody.container_ids if custody.container_ids else set()
    return not (labelled or present)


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
    raise StopRun(f"PM6 handoff unverified at 09:18 CST; both locks retained ({HOLDING})")


if __name__ == "__main__":
    os.umask(0o077)
    admit_by, deadline, active, marker, driver_pid, *paths = sys.argv[1:]
    with socket.socket(fileno=2) as channel:
        try:
            sys.exit(
                keep_locks(
                    channel,
                    tuple(map(Path, paths)),
                    float(admit_by),
                    float(deadline),
                    Path(active),
                    Path(marker),
                    int(driver_pid),
                )
            )
        except (OSError, StopRun) as exc:
            channel.sendall(str(exc).encode())
            sys.exit(1)
