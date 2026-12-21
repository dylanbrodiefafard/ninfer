"""Bounded production interlock for the native PM6 run."""

import json
import os
import re
import select
import signal
import socket
import stat
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path

from pm6_handoff import (
    CONTAINER_LABEL,
    DOCKER,
    HANDOFF,
    HANDOFF_START,
    IDENTITIES,
    LOCKS,
    PRODUCTION,
    START,
    StopRun,
    bounded_command,
    container_ids,
    kfd_idle,
    locks,
    nvidia_idle,
    query,
    same_pid,
    verify_handoff,
)
from pm6_schedule import finish, unit_empty


class Diagnostic:
    """Best-effort writes without changing the caller's file status flags."""

    def __init__(self, fd):
        self.fd = fd

    def write(self, text):
        with suppress(OSError):
            data = text.encode(errors="backslashreplace")
            if stat.S_ISSOCK(os.fstat(self.fd).st_mode):
                with socket.socket(fileno=os.dup(self.fd)) as conn:
                    conn.send(data, socket.MSG_DONTWAIT)
            else:
                fd = os.open(f"/proc/self/fd/{self.fd}", os.O_WRONLY | os.O_NONBLOCK | os.O_APPEND)
                try:
                    os.write(fd, data)
                finally:
                    os.close(fd)

    def flush(self):
        pass  # Writes are unbuffered.


LOG = Diagnostic(2)


def read_inventory(path):
    record = json.loads(path.read_text())
    uid = os.getuid()
    worker_slice = f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice"
    if (
        record["window"] != START
        or record["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        or record["worker_slice"] != worker_slice
        or record["container_labels"] != [CONTAINER_LABEL]
        or not isinstance(record["container_ids"], list)
        or any(not re.fullmatch(r"[0-9a-f]{64}", cid) for cid in record["container_ids"])
        or any(
            not re.fullmatch(r"ninfer-pm6-[a-z-]+-[0-9a-f]{32}\.service", unit)
            for unit in record["units"]
        )
    ):
        raise StopRun("unexpected PM6 identity record")
    if any(
        type(identity[key]) is not int or identity[key] <= 0
        for identity in recorded_processes(record)
        for key in ("pid", "start_ticks", "pgid")
    ):
        raise StopRun("invalid PM6 process identity")
    return record


def recorded_processes(record):
    return [
        record["driver"],
        record["keeper"],
        *(entry["launcher"] for entry in record["units"].values() if entry["launcher"]),
    ]


def flock_holders(paths):
    inodes = {}
    for path in paths:
        info = path.stat()
        inodes[(os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)] = path
    holders = {path: set() for path in paths}
    for line in Path("/proc/locks").read_text().splitlines():
        _, kind, _, mode, pid, inode, *_ = line.split()
        # Blocked waiters have an extra '->' field instead of the lock kind.
        if kind != "FLOCK" or mode != "WRITE":
            continue
        major, minor, number = inode.split(":")
        path = inodes.get((int(major, 16), int(minor, 16), int(number)))
        if path is not None:
            holders[path].add(int(pid))
    return holders


def inspect_locks(paths, deadline, *, log=LOG):
    openers = {}
    for path in paths:
        remaining = deadline - time.time()
        if remaining <= 0:
            raise StopRun("out of time inspecting PM6 locks")
        seconds = min(2, remaining)
        result = subprocess.run(
            bounded_command(["fuser", str(path)], seconds),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=seconds + 0.1,
            check=False,
        )
        pids = result.stdout.split()
        if (
            result.returncode not in (0, 1)
            or (result.returncode == 1 and (pids or result.stderr))
            or (result.returncode == 0 and not pids)
            or any(not pid.isdecimal() for pid in pids)
        ):
            raise StopRun(f"inconclusive fuser result for {path}: {result.stderr.strip()}")
        print(f"fuser {path}: {' '.join(pids) or 'no visible openers'}", file=log)
        openers[path] = set(map(int, pids))
    return openers


def release_holders(record, paths, deadline):
    openers = inspect_locks(paths, deadline)

    def holds_lock(pid):
        return any(pid in openers[path] & pids for path, pids in flock_holders(paths).items())

    for identity in recorded_processes(record):
        pid = identity["pid"]
        if not holds_lock(pid):
            continue
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            if not same_pid(identity):
                continue
            for sig in (signal.SIGCONT, signal.SIGTERM, signal.SIGKILL):
                if not holds_lock(pid):
                    break
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise StopRun(f"out of time releasing PM6 PID {pid}")
                try:
                    signal.pidfd_send_signal(fd, sig)
                except ProcessLookupError:
                    break
                grace = remaining if sig == signal.SIGKILL else min(0.25, remaining)
                if select.select([fd], [], [], grace)[0]:
                    break
            else:
                raise StopRun(f"PM6 lock holder {pid} did not exit")
        finally:
            os.close(fd)


def remove_owned_containers(owned, deadline):
    if owned:
        for cid in sorted(container_ids(deadline, label=CONTAINER_LABEL) & owned):
            query([*DOCKER, "rm", "--force", cid], deadline)


def wait_until(when):
    while (remaining := when - time.time()) > 0:
        time.sleep(min(1, remaining))


@contextmanager
def clearance(*, dry_run=False, identities=IDENTITIES, paths=LOCKS):
    if not dry_run and not HANDOFF_START <= time.time() < PRODUCTION:
        raise StopRun("invoke the production interlock between 09:16 and 09:20 CST")
    record = read_inventory(identities)
    if dry_run:
        inspect_locks(paths, time.time() + 5)
        Diagnostic(1).write(json.dumps(record, indent=2) + "\nNothing killed or started.\n")
        yield ()
        return

    # Let the native driver's own cutoff run first; do not race its final inventory.
    wait_until(HANDOFF)
    record = read_inventory(identities)
    worker_slice = Path(record["worker_slice"])
    # Allow the alarm delivery and reaping to settle at the cutoff boundary. A
    # surviving driver that does not hold a lock is not ours to signal.
    driver_grace = min(PRODUCTION, time.time() + 1)
    while same_pid(record["driver"]) and time.time() < driver_grace:
        time.sleep(0.05)
    if same_pid(record["driver"]):
        raise StopRun("PM6 driver is still alive after its cutoff")
    # Read the final inventory only after the driver can no longer change it.
    record = read_inventory(identities)
    for unit, entry in record["units"].items():
        if entry["launcher"] is not None and same_pid(entry["launcher"]):
            raise StopRun(f"PM6 submitter for {unit} is still alive")
        finish(unit, worker_slice / unit, None, PRODUCTION, subprocess.DEVNULL)
    owned = set(record["container_ids"])
    remove_owned_containers(owned, PRODUCTION)
    release_holders(record, paths, PRODUCTION)

    with locks(paths, PRODUCTION) as lock_files:
        verify_handoff(
            lambda limit: all(
                unit_empty(unit, worker_slice / unit, limit, subprocess.DEVNULL)
                for unit in record["units"]
            ),
            lambda limit: (
                not (
                    container_ids(limit, label=CONTAINER_LABEL)
                    or (owned and container_ids(limit) & owned)
                )
            ),
            nvidia_idle,
            kfd_idle,
            PRODUCTION,
            log=LOG,
        )
        yield lock_files


def checked(fd, dry_run):
    with socket.socket(fileno=fd) as peer, clearance(dry_run=dry_run) as files:
        socket.send_fds(peer, [b"R"], [file.fileno() for file in files])


def supervise(command, dry_run, seconds):
    # The watchdog owns only the interlock, not production. Transfer the locked open file
    # descriptions back without an unlock/reacquire gap and exec only on timely success.
    if seconds <= 0:
        raise StopRun("4-minute hard timeout expired")
    receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with receiver, sender:
        result = subprocess.run(
            [
                "timeout",
                "--signal=KILL",
                f"{seconds:.6f}s",
                sys.executable,
                __file__,
                "--check",
                str(sender.fileno()),
                "dry" if dry_run else "live",
            ],
            pass_fds=(sender.fileno(),),
            check=False,
        )
        if result.returncode in (-signal.SIGKILL, 124, 137):
            raise StopRun("4-minute hard timeout expired")
        if result.returncode:
            return 1
        receiver.setblocking(False)
        message, fds, flags, _ = socket.recv_fds(receiver, 1, len(LOCKS))
        try:
            if (
                message != b"R"
                or flags & socket.MSG_CTRUNC
                or len(fds) != (0 if dry_run else len(LOCKS))
            ):
                raise StopRun("invalid PM6 lock transfer")
            if not dry_run:
                for fd in fds:
                    os.set_inheritable(fd, True)
                os.execvp(command[0], command)
        finally:
            for fd in fds:
                os.close(fd)
    return 0


def main(args):
    try:
        if len(args) == 3 and args[0] == "--check":
            checked(int(args[1]), args[2] == "dry")
            return 0
        started, args = args[0], args[1:]
        if args == ["--dry-run"]:
            dry_run, command = True, []
        elif len(args) > 1 and args[0] == "--":
            dry_run, command = False, args[1:]
        else:
            LOG.write("usage: pm6-handoff.sh --dry-run | -- PRODUCTION_COMMAND [ARG ...]\n")
            return 2
        elapsed = time.clock_gettime(time.CLOCK_BOOTTIME) - float(started)
        return supervise(command, dry_run, 240 - elapsed)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        StopRun,
        subprocess.SubprocessError,
    ) as exc:
        LOG.write(f"PM6 production interlock: DO NOT START: {exc}\n")
        return 1


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main(sys.argv[1:]))
