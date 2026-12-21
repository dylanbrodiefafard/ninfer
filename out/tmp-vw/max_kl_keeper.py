"""Independent, bounded custody of the measurement lease and its host worker."""

import ctypes
import os
import select
import signal
import socket
import subprocess as sp
import sys
import time
from contextlib import suppress
from pathlib import Path

from max_leak import write_seal
from stage1 import GIB, check_ram, require

TERM_GRACE = 2
KILL_GRACE = 3
CLEANUP_BUDGET = TERM_GRACE + KILL_GRACE + 1


def pid_identity(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    return dict(pid=pid, start_ticks=int(fields[19]), pgid=int(fields[2]))


def run(guard, command, fds, *, env, stdout, progress):
    """Transfer custody before starting a worker; closing the control socket requests teardown."""
    guard.check()
    hard_lease = max(0, guard.deadline - time.monotonic()) + CLEANUP_BUDGET
    channel, peer = socket.socketpair()
    with channel, peer:
        keeper = sp.Popen(
            [
                # An independent hard cutoff also covers a keeper stuck publishing its inventory.
                "timeout",
                "--foreground",
                "--signal=KILL",
                f"{hard_lease:.6f}s",
                sys.executable,
                __file__,
                str(peer.fileno()),
                str(os.getpid()),
                str(guard.deadline),
                str(guard.stall),
                progress,
                guard.work / "keeper.json",
                ",".join(map(str, fds)),
                *command,
            ],
            pass_fds=(*fds, peer.fileno()),
            start_new_session=True,
            stdin=sp.DEVNULL,
            stdout=stdout,
            stderr=sp.STDOUT,
            env=env,
        )
        peer.close()
        try:
            while keeper.poll() is None:
                guard.check()
                try:
                    keeper.wait(timeout=0.2)
                except sp.TimeoutExpired:
                    continue
            require(keeper.returncode == 0, f"measurement keeper exit {keeper.returncode}")
        finally:
            channel.close()
            # Custody remains with the keeper even if this launcher is killed during the wait.
            keeper.wait(timeout=CLEANUP_BUDGET + 1)


def group_alive(pgid):
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            with suppress(FileNotFoundError, ProcessLookupError):
                fields = (entry / "stat").read_bytes().rsplit(b") ", 1)[1].split()
                if int(fields[2]) == pgid and fields[0] not in (b"Z", b"X"):
                    return True
    return False


def drain(job):
    # Do not reap the session leader until teardown is complete: its PID pins the group ID.
    for signum, grace in ((signal.SIGTERM, TERM_GRACE), (signal.SIGKILL, KILL_GRACE)):
        if not group_alive(job.pid):
            return True
        with suppress(ProcessLookupError):
            os.killpg(job.pid, signum)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not group_alive(job.pid):
                return True
            time.sleep(0.05)
    return not group_alive(job.pid)


def stamp(path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def keep(channel, launcher, deadline, stall, progress, inventory, command):
    # EOF also covers SIGKILL of the launcher. The worker inherits neither the control
    # socket nor the lease descriptors, so it cannot keep production fenced indefinitely.
    launcher_identity = pid_identity(launcher)
    require(not select.select([channel], [], [], 0)[0], "measurement launcher disappeared")
    require(time.monotonic() < deadline, "measurement time cap reached")
    job = sp.Popen(
        [sys.executable, __file__, "--worker", str(os.getpid()), *command],
        stdin=sp.PIPE,
        start_new_session=True,
    )
    try:
        write_seal(
            inventory,
            dict(
                boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                launcher=launcher_identity,
                keeper=pid_identity(os.getpid()),
                lease_timer=pid_identity(os.getppid()),
                worker=pid_identity(job.pid),
                deadline_monotonic=deadline,
            ),
        )
        require(not select.select([channel], [], [], 0)[0], "measurement launcher disappeared")
        previous, last = stamp(progress), time.monotonic()
        require(last < deadline, "measurement time cap reached")
        with job.stdin as start:
            start.write(b"R")
        while (remaining := deadline - time.monotonic()) > 0:
            if os.waitid(os.P_PID, job.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                require(not group_alive(job.pid), "measurement left live children")
                status = job.wait()
                require(status == 0, f"measurement worker exit {status}")
                return
            if (current := stamp(progress)) != previous:
                previous, last = current, time.monotonic()
            require(time.monotonic() - last < stall, "measurement stalled")
            check_ram(20 * GIB)
            require(
                not select.select([channel], [], [], min(1, remaining))[0],
                "measurement launcher disappeared",
            )
        raise RuntimeError("measurement time cap reached")
    finally:
        job.stdin.close()
        if job.returncode is None:
            require(drain(job), "measurement cleanup cutoff: worker group not verified empty")
            job.wait(timeout=0.5)


def exec_worker(keeper, command):
    libc = ctypes.CDLL(None, use_errno=True)
    # PR_SET_PDEATHSIG covers loss of the custodian itself; check the fork-to-prctl race.
    pr_set_pdeathsig = 1
    if libc.prctl(pr_set_pdeathsig, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot install keeper death signal")
    require(os.getppid() == keeper, "measurement keeper disappeared")
    require(os.read(0, 1) == b"R", "measurement launch was not authorized")
    os.execv(command[0], command)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        exec_worker(int(sys.argv[2]), sys.argv[3:])
    else:
        fd, launcher, deadline, stall, progress, inventory, fds, *command = sys.argv[1:]
        try:
            with socket.socket(fileno=int(fd)) as channel:
                keep(
                    channel,
                    int(launcher),
                    float(deadline),
                    float(stall),
                    Path(progress),
                    Path(inventory),
                    command,
                )
        finally:
            # Release custody before any failure diagnostics can touch the log.
            for held in fds.split(","):
                os.close(int(held))
