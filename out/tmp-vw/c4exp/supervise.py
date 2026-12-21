"""C4 native GPU custody and production interlock, adapted from PM6."""

import fcntl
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
import uuid
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

from receipts import publish

HERE = Path(__file__).resolve().parent
GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
LOCKS = (
    Path("/tmp/ninfer-gpu-queue.lock"),
    Path("/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock"),
)
LEASE = 180  # No new heartbeat after failure; leave margin inside the four-minute bound.
BOOT = Path("/proc/sys/kernel/random/boot_id")
SLICE = Path(
    f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice"
)
ENV = (
    "PI_WORKER_ROOT",
    "CUDA_CACHE_PATH",
    "HIP_VISIBLE_DEVICES",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTORCH_ALLOC_CONF",
    "ROCR_VISIBLE_DEVICES",
    "TMPDIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCHINDUCTOR_COMPILE_THREADS",
    "TRITON_CACHE_DIR",
    "XDG_CACHE_HOME",
)


class StopRun(Exception):
    pass


def diagnostics(text):
    # A stopped log consumer must not hold up production or lock release.
    with suppress(OSError):
        data = (text + "\n").encode(errors="backslashreplace")
        if stat.S_ISSOCK(os.fstat(2).st_mode):
            with socket.socket(fileno=os.dup(2)) as channel:
                channel.send(data, socket.MSG_DONTWAIT)
        else:
            fd = os.open("/proc/self/fd/2", os.O_WRONLY | os.O_NONBLOCK | os.O_APPEND)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)


@contextmanager
def locks(paths, deadline):
    with ExitStack() as stack:
        # Neither filesystem open may delay release of the other lock.
        files = [stack.enter_context(path.open("r+")) for path in paths]
        for path, fd in zip(paths, files, strict=True):
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        raise StopRun(f"busy lock: {path.name}") from None
                    time.sleep(min(0.25, remaining))
        yield files


def pid_identity(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    return {"pid": pid, "start_ticks": int(fields[19]), "pgid": int(fields[2])}


@contextmanager
def pid_handle(identity):
    fd = None
    try:
        if identity is not None:
            try:
                fd = os.pidfd_open(identity["pid"])
                if pid_identity(identity["pid"]) != identity:
                    os.close(fd)
                    fd = None
            except (FileNotFoundError, ProcessLookupError):
                if fd is not None:
                    os.close(fd)
                fd = None
        yield fd
    finally:
        if fd is not None:
            os.close(fd)


def alive(identity):
    with pid_handle(identity) as fd:
        return fd is not None and not select.select([fd], [], [], 0)[0]


def signal_pid(identity, sig):
    with pid_handle(identity) as fd, suppress(ProcessLookupError):
        if fd is not None:
            signal.pidfd_send_signal(fd, sig)


def inventory(path):
    record = json.loads(path.read_text())
    if (
        record["boot_id"] != BOOT.read_text().strip()
        or not re.fullmatch(r"ninfer-c4exp-[0-9a-f]{32}\.service", record["unit"])
        or type(record["verified"]) is not bool
        or not all(
            record[k] is None
            or all(
                type(record[k][f]) is int and record[k][f] > 0
                for f in ("pid", "start_ticks", "pgid")
            )
            for k in ("driver", "keeper", "launcher")
        )
        or record["driver"] is None
        or record["keeper"] is None
    ):
        raise StopRun("invalid C4 launch identity (or a different boot)")
    return record


def publish_launch(path, record):
    # Reuse PM6's publication lock before either GPU lock is opened. A new lease cannot
    # overwrite an unresolved scope, even if the old keeper has reached its hard cutoff.
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            old = inventory(path)
        except FileNotFoundError:
            pass
        else:
            if not old["verified"] or alive(old["driver"]) or alive(old["keeper"]):
                raise StopRun("unresolved C4 launch identity; run the production interlock")
        publish(path, record)
    finally:
        os.close(fd)


def keep(channel, cutoff, path, unit, driver, *, watchdog, paths=LOCKS, lease=LEASE):
    """Sole lock owner; a kernel timer remains armed even after control-channel EOF."""
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})

    hard = time.monotonic() + cutoff - time.time() if cutoff else None

    def renew():
        nonlocal expires
        remaining = min(lease, cutoff - time.time(), hard - time.monotonic()) if cutoff else lease
        if remaining <= 0:
            raise StopRun("C4 lease already expired")
        expires = time.monotonic() + remaining
        signal.setitimer(signal.ITIMER_REAL, remaining)

    expires = 0
    renew()
    # Prepublish the exact service ID, even if submission later fails or races cancellation.
    record = dict(
        boot_id=BOOT.read_text().strip(),
        unit=unit,
        driver=driver,
        keeper=pid_identity(os.getpid()),
        launcher=None,
        verified=False,
    )
    publish_launch(path, record)
    with ExitStack() as stack:
        driver_fd = stack.enter_context(pid_handle(driver))
        try:
            if driver_fd is None or select.select([driver_fd], [], [], 0)[0]:
                raise StopRun("C4 driver exited before taking custody")
            stack.enter_context(locks(paths, time.time()))
        except (OSError, StopRun):
            # No READY was sent and this identity could not have launched a worker.
            record["verified"] = True
            publish(path, record)
            raise
        channel.setblocking(False)
        with suppress(OSError):
            channel.sendall(b"READY")
        connected = True
        while (remaining := expires - time.monotonic()) > 0 and (
            not cutoff or time.time() < cutoff
        ):
            watchdog()
            try:
                readable, _, _ = select.select(
                    [channel] if connected else [], [], [], min(1, remaining)
                )
                if readable:
                    msg = channel.recv(8)
                    if msg == b"R":
                        return 0
                    if (
                        msg == b"H"
                        and time.monotonic() < expires
                        and not select.select([driver_fd], [], [], 0)[0]
                    ):
                        renew()
                    connected = bool(msg)
            except OSError:
                connected = False
    return 1


def bounded(args, seconds):
    return ["timeout", "--foreground", "--signal=KILL", f"{max(0.000001, seconds):.6f}s", *args]


def query(args, deadline, *, check=True):
    seconds = min(2, deadline - time.time())
    if seconds <= 0:
        raise StopRun("C4 handoff deadline reached")
    return subprocess.run(
        bounded(args, seconds),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=seconds + 0.2,
        check=check,
    )


def systemctl(unit, args, deadline, *, check=True):
    return query(["systemctl", "--user", *args, "--", unit], deadline, check=check)


def unit_empty(unit, deadline):
    result = systemctl(
        unit, ["show", "-p", "ActiveState", "-p", "ControlGroup", "-p", "Job"], deadline
    )
    props = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    cgroup = SLICE / unit
    if (
        props.get("ActiveState") not in ("inactive", "failed")
        or props.get("Job") != ""
        or props.get("ControlGroup") not in ("", f"/{cgroup.relative_to('/sys/fs/cgroup')}")
    ):
        return False
    try:
        return "populated 0" in (cgroup / "cgroup.events").read_text().splitlines()
    except FileNotFoundError:
        return True


def finish(unit, deadline):
    if unit_empty(unit, deadline):
        return
    # KillMode=control-group also covers descendants which have called setsid().
    systemctl(unit, ["stop", "--no-block"], deadline, check=False)
    while not unit_empty(unit, deadline):
        time.sleep(0.1)


def gpu_idle(deadline):
    active = query(
        ["nvidia-smi", "--id", GPU, "--query-compute-apps=pid", "--format=csv,noheader"], deadline
    )
    kfd = any(p.name.isdecimal() for p in Path("/sys/class/kfd/kfd/proc").iterdir())
    return not active.stdout.strip() and not kfd


def verify_handoff(settled, deadline):
    clean_since = None
    while time.time() < deadline:
        try:
            clear = settled(deadline) and gpu_idle(deadline)
        except (OSError, StopRun, subprocess.SubprocessError):
            clear = False
        if clear:
            now = time.monotonic()
            if clean_since is None:
                clean_since = now
            if now - clean_since >= 5 and time.time() < deadline:
                return
        else:
            clean_since = None
        time.sleep(min(1, max(0, deadline - time.time())))
    raise StopRun("GPU or worker clearance unverified by deadline")


def notify_watchdog():
    address = os.environ["NOTIFY_SOCKET"]
    if address.startswith("@"):
        address = "\0" + address[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as channel:
        channel.sendto(b"WATCHDOG=1", address)


def guard(path, unit, launch_by, end, args):
    """Independent service guard; manager watchdog bounds a stuck guard as well."""
    if time.time() >= launch_by or Path("/proc/self/cgroup").read_text().strip() != (
        f"0::/{(SLICE / unit).relative_to('/sys/fs/cgroup')}"
    ):
        return 125
    record = inventory(path)
    if record["unit"] != unit or not alive(record["driver"]) or not alive(record["keeper"]):
        return 125
    signal.signal(signal.SIGTERM, lambda _sig, _frame: None)
    monotonic_end = time.monotonic() + end - time.time() if end else 0
    child = subprocess.Popen(args, stdin=subprocess.DEVNULL)
    while True:
        status = child.poll()
        if status is not None:
            return status
        if (
            not alive(record["driver"])
            or not alive(record["keeper"])
            or (end and (time.time() >= end or time.monotonic() >= monotonic_end))
        ):
            # Returning stops the whole service (ExitType=main), not just this leader.
            return 124
        notify_watchdog()
        time.sleep(0.25)


def queue(py, units):
    """Run every probe, input validation, replay, and report in the owned worker scope."""
    work = Path(os.environ["PI_WORKER_ROOT"]) / "c4exp"
    work.joinpath("tmp").mkdir(exist_ok=True)
    work.joinpath("cache").mkdir(exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    for unit in units:
        verify_handoff(lambda _deadline: True, time.time() + 12)
        with Path("/proc/meminfo").open() as info:
            available = next(
                int(line.split()[1]) * 1024 for line in info if line.startswith("MemAvailable:")
            )
        cgroup = SLICE / Path("/proc/self/cgroup").read_text().strip().rsplit("/", 1)[-1]
        for group in (cgroup, *cgroup.parents):
            if not group.is_relative_to("/sys/fs/cgroup"):
                break
            limit = (
                (group / "memory.max").read_text().strip()
                if (group / "memory.max").exists()
                else "max"
            )
            if limit != "max":
                available = min(available, int(limit) - int((group / "memory.current").read_text()))
        if available < 45 * 1024**3:
            raise StopRun("host or worker memory headroom below 45 GiB")
        with (work / f"{unit}.log").open("ab") as log:
            run = subprocess.run(
                [py, "-u", HERE / "replay.py", unit], stdout=log, stderr=log, check=False
            )
        if run.returncode:
            raise StopRun(f"{unit} failed; see its private log")
    return 0


def launch(path, end, py, units):
    # Give the independent manager watchdog time to reap a stopped keeper by end + 240.
    cutoff = end + 220 if end else 0
    unit = f"ninfer-c4exp-{uuid.uuid4().hex}.service"
    channel, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with channel, peer:
        keeper = subprocess.Popen(
            [
                "systemd-run",
                "--user",
                "--quiet",
                "--wait",
                "--pipe",
                "--collect",
                "--slice=app.slice",
                f"--unit={unit.removesuffix('.service')}-lease.service",
                "--property=Type=exec",
                "--property=WatchdogSec=10s",
                "--property=WatchdogSignal=SIGKILL",
                sys.executable,
                __file__,
                "keeper",
                str(cutoff),
                str(path),
                unit,
                json.dumps(pid_identity(os.getpid())),
            ],
            stdin=peer,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        peer.close()
        channel.settimeout(8)
        if channel.recv(8) != b"READY":
            raise StopRun("C4 keeper did not acquire both locks")
        record = inventory(path)
        launch_by = min(time.time() + 5, end) if end else time.time() + 5
        command = [
            "systemd-run",
            "--user",
            "--quiet",
            "--wait",
            "--collect",
            "--slice=app.slice",
            f"--unit={unit}",
            f"--working-directory={os.getcwd()}",
            "--property=Type=exec",
            "--property=KillMode=control-group",
            "--property=TimeoutStartSec=5s",
            "--property=TimeoutStopSec=4s",
            "--property=WatchdogSec=16s",
            "--property=WatchdogSignal=SIGKILL",
            "--property=UMask=0077",
            "--property=Nice=-5",
            *(f"--setenv={key}={os.environ[key]}" for key in ENV),
            sys.executable,
            __file__,
            "guard",
            str(path),
            unit,
            str(launch_by),
            str(end),
            sys.executable,
            __file__,
            "queue",
            py,
            *units,
        ]
        client = None
        try:
            client = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            record["launcher"] = pid_identity(client.pid)
            publish(path, record)
            next_probe = time.monotonic() + 6  # Let the manager complete the five-second start.
            while client.poll() is None:
                if end and time.time() >= end:
                    break
                if time.monotonic() >= next_probe:
                    # An unreaped submitter does not justify renewing a dead/stalled service.
                    active = systemctl(
                        unit, ["show", "-p", "ActiveState", "--value"], time.time() + 2
                    )
                    if active.stdout.strip() != "active":
                        break
                    next_probe = time.monotonic() + 3
                channel.sendall(b"H")
                time.sleep(1)
        finally:
            # No renewals during teardown. Both the manager and the kernel must report exit.
            deadline = min(time.time() + 25, cutoff) if cutoff else time.time() + 25
            finish(unit, deadline)
            if client is not None:
                client.wait(timeout=max(0, deadline - time.time()))
            verify_handoff(lambda when: unit_empty(unit, when), deadline)
            record["verified"] = True
            publish(path, record)
            channel.sendall(b"R")
            if keeper.wait(timeout=max(0, deadline - time.time())) != 0:
                raise StopRun("C4 keeper did not acknowledge release")
        if end and time.time() >= end:
            return 0
        if client.returncode:
            raise StopRun("C4 worker failed; see private unit logs or the user journal")
        return 0


def clear_for_production(path, channel, deadline):
    record = inventory(path)
    unit = record["unit"]
    signal_pid(record["driver"], signal.SIGTERM)
    grace = min(deadline, time.time() + 30)
    while alive(record["driver"]) and time.time() < grace:
        time.sleep(0.1)
    if alive(record["driver"]):
        signal_pid(record["driver"], signal.SIGKILL)
    while alive(record["driver"]):
        if time.time() >= deadline:
            raise StopRun("C4 driver did not exit")
        time.sleep(0.1)
    record = inventory(path)
    if record["unit"] != unit:
        raise StopRun("C4 launch identity changed during production handoff")
    # Do not reap/kill a systemd submitter as a substitute for stopping the service.
    finish(unit, deadline)
    verify_handoff(lambda when: not alive(record["launcher"]) and unit_empty(unit, when), deadline)
    signal_pid(record["keeper"], signal.SIGKILL)
    with locks(LOCKS, deadline) as files:
        verify_handoff(lambda when: unit_empty(unit, when), deadline)
        # Do not overwrite an independently published identity while contending for locks.
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if inventory(path)["unit"] != unit:
                raise StopRun("another C4 launch published during production handoff")
            record["verified"] = True
            publish(path, record)
            socket.send_fds(channel, [b"R"], [file.fileno() for file in files])
        finally:
            os.close(fd)


def production(path, command, deadline):
    # PM6's independent cutoff and FD transfer avoid both indefinite restart waits and an
    # unlock/reacquire gap. The watchdog never encloses the production command itself.
    seconds = deadline - time.time()
    if seconds <= 0 or not command:
        raise StopRun("handoff requires a production command and an unexpired cutoff")
    receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with receiver, sender:
        status = subprocess.run(
            [
                "timeout",
                "--signal=KILL",
                f"{seconds:.6f}s",
                sys.executable,
                __file__,
                "clear",
                str(path),
                str(sender.fileno()),
                str(deadline),
            ],
            pass_fds=(sender.fileno(),),
            check=False,
        ).returncode
        if status or time.time() >= deadline:
            raise StopRun("C4 production handoff did not clear within four minutes")
        receiver.setblocking(False)
        msg, fds, flags, _ = socket.recv_fds(receiver, 1, len(LOCKS))
        try:
            if msg != b"R" or flags & socket.MSG_CTRUNC or len(fds) != len(LOCKS):
                raise StopRun("invalid C4 lock transfer")
            for fd in fds:
                os.set_inheritable(fd, True)
            os.execvp(command[0], command)
        finally:
            for fd in fds:
                os.close(fd)


def interrupted(_sig, _frame):
    # Do not interrupt a finite cleanup twice.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    raise StopRun("C4 interrupted")


def main(args):
    mode, *args = args
    if mode == "keeper":
        cutoff, path, unit, driver = args
        with socket.socket(fileno=0) as channel:
            return keep(
                channel,
                float(cutoff),
                Path(path),
                unit,
                json.loads(driver),
                watchdog=notify_watchdog,
            )
    if mode == "guard":
        path, unit, launch_by, end, *command = args
        return guard(Path(path), unit, float(launch_by), float(end), command)
    if mode == "queue":
        return queue(args[0], args[1:])
    if mode == "clear":
        path, fd, deadline = args
        with socket.socket(fileno=int(fd)) as channel:
            clear_for_production(Path(path), channel, float(deadline))
        return 0
    if mode == "production":
        path, started, *command = args
        elapsed = time.clock_gettime(time.CLOCK_BOOTTIME) - float(started)
        return production(Path(path), command, time.time() + 240 - elapsed)
    if mode == "launch":
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupted)
        path, end, py, *units = args
        return launch(Path(path), float(end), py, units)
    raise StopRun("unknown C4 supervisor mode")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, StopRun, subprocess.SubprocessError) as error:
        diagnostics(f"C4: {error}")
        sys.exit(1)
